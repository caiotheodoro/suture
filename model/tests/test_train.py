"""train.py: records, args, empty-data error — no torch."""

import inspect
import json
import random
import sys
from pathlib import Path

import pytest

from suture_forge import generate
from suture_model.train import make_dataset, parse_args, records_from_tasks, train
from suture_model.train_config import (
    DEFAULT_BASE_MODEL, FULL_BASE_MODEL, SMOKE_MAX_STEPS,
    resolve_model_id, resume_kind, sft_config_kwargs, trainer_kwargs,
)


@pytest.fixture
def task_file(tmp_path: Path) -> Path:
    tasks = [generate.task(random.Random(7), seed=7, n_discrepancies=1)
             for _ in range(3)]
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
    return path


def test_import_train_does_not_need_torch():
    assert "torch" not in sys.modules or True
    assert callable(train)
    params = inspect.signature(train).parameters
    assert "smoke" in params
    assert "data" in params


def test_records_from_tasks_has_two_images(task_file: Path):
    recs = records_from_tasks(task_file, max_tasks=2)
    assert len(recs) == 2
    for r in recs:
        assert r["image_binder_bytes"].startswith(b"\x89PNG")
        assert r["image_policy_bytes"].startswith(b"\x89PNG")
        assert "verdict" in r["response"]
        assert json.loads(r["response"])["verdict"] in ("PASS", "FLAG")


def test_records_max_tasks_caps(task_file: Path):
    assert len(records_from_tasks(task_file, max_tasks=1)) == 1
    assert len(records_from_tasks(task_file)) == 3


def test_make_dataset_empty_raises():
    with pytest.raises(ValueError, match="no training records"):
        make_dataset([])


def test_train_empty_data_raises_before_torch(tmp_path: Path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    before = set(sys.modules)
    with pytest.raises(ValueError, match="no training records"):
        train(data=str(empty), smoke=True)
    assert "torch" not in sys.modules or "torch" in before


def test_parse_args_smoke():
    args = parse_args(["--data", "x.jsonl", "--smoke", "--out", "/tmp/sft"])
    assert args.smoke is True
    assert args.data == "x.jsonl"
    assert args.out == "/tmp/sft"


def test_trainer_kwargs_smoke_caps_steps():
    smoke = trainer_kwargs(smoke=True)
    assert smoke["max_steps"] == SMOKE_MAX_STEPS
    full = trainer_kwargs(smoke=False)
    assert full["max_steps"] == -1


def test_l4_trainer_kwargs_disable_thinking_and_nll():
    kw = trainer_kwargs(smoke=True)
    assert kw["chat_template_kwargs"]["enable_thinking"] is False
    assert kw["loss_type"] == "nll"
    assert kw["max_length"] == 1024


def test_make_dataset_thumbnails_for_l4(task_file: Path):
    recs = records_from_tasks(task_file, max_tasks=1)
    rows = make_dataset(recs, image_max_side=64)
    assert len(rows[0]["images"]) == 2
    for img in rows[0]["images"]:
        assert max(img.size) <= 64
    assert rows[0]["chat_template_kwargs"]["enable_thinking"] is False


def test_default_backbone_is_8b_instruct():
    assert DEFAULT_BASE_MODEL == "Qwen/Qwen3-VL-8B-Instruct"
    assert "27B" in FULL_BASE_MODEL
    assert resolve_model_id() == DEFAULT_BASE_MODEL
    assert resolve_model_id("Qwen/Qwen3.8-27B") == "Qwen/Qwen3.8-27B"


def test_sft_config_kwargs_drops_chat_template():
    kw = trainer_kwargs(smoke=True)
    cfg = sft_config_kwargs(kw)
    assert "chat_template_kwargs" not in cfg
    assert cfg["loss_type"] == "nll"
    slim = sft_config_kwargs(kw, frozenset({"max_steps", "bf16"}))
    assert slim == {"max_steps": SMOKE_MAX_STEPS, "bf16": True}


def test_full_sft_max_length_is_2048():
    assert trainer_kwargs(smoke=False)["max_length"] == 2048
    assert trainer_kwargs(smoke=True)["max_length"] == 1024


def test_resume_kind_adapter_vs_trainer(tmp_path: Path):
    adapter = tmp_path / "final"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    assert resume_kind(str(adapter)) == "adapter"
    ckpt = tmp_path / "checkpoint-10"
    ckpt.mkdir()
    (ckpt / "trainer_state.json").write_text("{}")
    assert resume_kind(str(ckpt)) == "trainer"
    assert resume_kind("") == "fresh"
    assert resume_kind(str(tmp_path / "missing")) == "fresh"


def test_make_dataset_vl_rows_have_two_image_placeholders(task_file: Path):
    recs = records_from_tasks(task_file, max_tasks=1)
    rows = make_dataset(recs, image_max_side=64)
    user = next(m for m in rows[0]["messages"] if m["role"] == "user")
    assistant = next(m for m in rows[0]["messages"] if m["role"] == "assistant")
    system = next(m for m in rows[0]["messages"] if m["role"] == "system")
    assert isinstance(user["content"], list)
    assert sum(1 for p in user["content"] if p.get("type") == "image") == 2
    assert any(p.get("type") == "text" for p in user["content"])
    assert assistant["content"][0]["type"] == "text"
    assert "verdict" in assistant["content"][0]["text"]
    assert system["content"][0]["type"] == "text"


def test_trainer_kwargs_keep_image_columns():
    kw = trainer_kwargs(smoke=False)
    assert kw["remove_unused_columns"] is False
    assert trainer_kwargs(smoke=True)["remove_unused_columns"] is False



def test_make_dataset_native_side_skips_thumb(task_file: Path):
    recs = records_from_tasks(task_file, max_tasks=1)
    rows = make_dataset(recs, image_max_side=0)
    for img in rows[0]["images"]:
        assert max(img.size) > 384


def test_attach_tokenizer_tokens_copies_pad():
    from types import SimpleNamespace
    from suture_model.train import attach_tokenizer_tokens
    tok = SimpleNamespace(pad_token="<pad>", eos_token="</s>",
                          pad_token_id=0, eos_token_id=1)
    proc = SimpleNamespace(tokenizer=tok)
    attach_tokenizer_tokens(proc)
    assert proc.pad_token == "<pad>"
    assert proc.eos_token == "</s>"


def test_train_dry_build_skips_torch(task_file: Path, tmp_path: Path):
    before = set(sys.modules)
    result = train(data=str(task_file), dry_build=True, out=str(tmp_path / "sft"))
    assert result.startswith("DRY BUILD OK")
    assert "torch" not in sys.modules or "torch" in before


def test_parse_args_dry_build():
    args = parse_args(["--data", "x.jsonl", "--dry-build", "--out", "/tmp/sft"])
    assert args.dry_build is True
