"""ReST-EM: keep the best oracle trace per prompt, hard slice."""

import json
import random

from suture_forge.generate import task
from suture_model.dataset_builder import convert_verdict
from suture_model.restem import (
    best_oracle_trace, hard_slice, label_from_samples, merge_unique,
    sample_pool, _load_tasks,
)
from suture_model.rlvr_reward import rlvr_reward


EMPTY_PASS = '{"verdict":"PASS","discrepancies":[]}'


def _gold(t) -> str:
    return json.dumps(convert_verdict(t.expected), separators=(",", ":"))


def test_best_oracle_trace_picks_gold_over_empty_pass():
    t = task(random.Random(41), seed=41, n_discrepancies=1)
    gold = _gold(t)
    best = best_oracle_trace([EMPTY_PASS, gold, "not json"], t.expected)
    assert rlvr_reward(best, t.expected) >= rlvr_reward(gold, t.expected)
    assert json.loads(best)["discrepancies"]


def test_label_from_samples_falls_back_to_gold():
    t = task(random.Random(42), seed=42, n_discrepancies=1)
    labeled = label_from_samples(t, [EMPTY_PASS, "not json"])
    assert labeled.expected.discrepancies
    assert {d.type for d in labeled.expected.discrepancies} == {
        d.type for d in t.expected.discrepancies
    }


def test_hard_slice_takes_highest_difficulty():
    rng = random.Random(43)
    tasks = [
        task(rng, seed=43, n_discrepancies=1, difficulty=round(i / 10, 2))
        for i in range(10)
    ]
    hard = hard_slice(tasks, frac=0.2)
    assert len(hard) == 2
    assert min(t.difficulty for t in hard) >= 0.8


def test_merge_unique_drops_held_out_seed():
    ok = task(random.Random(44), seed=44, n_discrepancies=1)
    held = ok.model_copy(update={"seed": 777, "task_id": "pol-777-x"})
    merged = merge_unique([ok, held])
    assert [t.task_id for t in merged] == [ok.task_id]


def test_sample_pool_appends_and_skips(tmp_path):
    t = task(random.Random(45), seed=45, n_discrepancies=1)
    out = tmp_path / "restem.jsonl"
    n = {"calls": 0}

    def complete(*_a):
        n["calls"] += 1
        return EMPTY_PASS

    sample_pool([t], complete, 2, out_path=out)
    assert len(_load_tasks(out)) == 1
    assert n["calls"] == 2
    sample_pool([t], complete, 2, out_path=out)
    assert len(_load_tasks(out)) == 1
    assert n["calls"] == 2
