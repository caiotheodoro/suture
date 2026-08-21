"""Oracle-filtered Luna distill: keep listing traces, never mix 777."""

import json
import random
from pathlib import Path

from suture_forge.generate import task
from suture_forge.schema import Task
from suture_model.dataset_builder import convert_verdict
from suture_model.distill import (
    EMPTY_PASS,
    choose_distill_json,
    reject_contaminated,
    verdict_json_schema,
)
from suture_model.rlvr_reward import rlvr_reward
from suture_model.schema import DISCREPANCY_TYPE_IDS


def _gold_json(t) -> str:
    return json.dumps(convert_verdict(t.expected), separators=(",", ":"))


def test_filter_prefers_gold_listing_over_empty_pass():
    t = task(random.Random(31), seed=31, n_discrepancies=1)
    assert t.expected.discrepancies
    chosen = choose_distill_json(EMPTY_PASS, t.expected)
    assert json.loads(chosen)["discrepancies"]
    assert rlvr_reward(chosen, t.expected) > rlvr_reward(EMPTY_PASS, t.expected)


def test_filter_keeps_teacher_when_it_beats_pass():
    t = task(random.Random(32), seed=32, n_discrepancies=1)
    teacher = _gold_json(t)
    chosen = choose_distill_json(teacher, t.expected)
    assert json.loads(chosen)["verdict"] == t.expected.verdict
    assert json.loads(chosen)["discrepancies"]


def test_reject_contaminated_drops_777_ids_and_signatures(tmp_path: Path):
    hold = [task(random.Random(777 + i), seed=777, n_discrepancies=1) for i in range(3)]
    ok = task(random.Random(11), seed=11, n_discrepancies=1)
    leaked = hold[0].model_copy(update={"task_id": "pol-11-leaked", "seed": 11})
    kept = reject_contaminated([ok, leaked, hold[1]], blocked=hold)
    ids = {t.task_id for t in kept}
    assert ok.task_id in ids
    assert leaked.task_id not in ids
    assert all(t.seed != 777 for t in kept)
    assert all(not t.task_id.startswith("pol-777-") for t in kept)


def test_verdict_json_schema_locks_type_enum():
    schema = verdict_json_schema()
    inner = schema["json_schema"]["schema"]
    typ = inner["properties"]["discrepancies"]["items"]["properties"]["type"]
    assert typ["enum"] == list(DISCREPANCY_TYPE_IDS)
    assert inner["properties"]["verdict"]["enum"] == ["PASS", "FLAG"]
