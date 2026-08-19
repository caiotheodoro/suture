"""RLVR reward: raw completion -> forge oracle scalar. No GPU."""

import json
import random

from suture_forge.generate import task
from suture_model.dataset_builder import convert_verdict
from suture_model.rlvr_reward import oracle_reward_func, rlvr_reward


def _gold(t) -> str:
    return json.dumps(convert_verdict(t.expected), separators=(",", ":"))


def test_rlvr_reward_unparseable_is_minus_one():
    t = task(random.Random(21), seed=21, n_discrepancies=1)
    assert rlvr_reward("not json", t.expected) == -1.0


def test_rlvr_reward_perfect_match_beats_unparseable():
    t = task(random.Random(20), seed=20, n_discrepancies=1)
    assert rlvr_reward(_gold(t), t.expected) > rlvr_reward("nope", t.expected)


def test_oracle_reward_func_batch_aligned():
    tasks = [task(random.Random(22 + i), seed=22 + i, n_discrepancies=1)
             for i in range(3)]
    completions = [_gold(t) for t in tasks]
    expected = [t.expected.model_dump_json() for t in tasks]
    rewards = oracle_reward_func(completions, expected)
    assert len(rewards) == 3
    assert all(r > -1.0 for r in rewards)


def test_oracle_reward_func_accepts_conversational_completions():
    t = task(random.Random(23), seed=23, n_discrepancies=1)
    raw = _gold(t)
    completions = [[{"role": "assistant",
                     "content": [{"type": "text", "text": raw}]}]]
    rewards = oracle_reward_func(completions, [t.expected.model_dump_json()])
    assert len(rewards) == 1
    assert rewards[0] > -1.0
