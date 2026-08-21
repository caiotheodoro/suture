"""GRPO kwargs and RLVR record parsing — no torch."""

import json

from suture_model.train_config import (
    IMAGE_MAX_SIDE, RLVR_SMOKE_MAX_STEPS, SMOKE_IMAGE_MAX_SIDE,
    grpo_kwargs, grpo_trainer_kwargs, rlvr_records_from_bytes,
)
from suture_model.rlvr_train import rlvr_image_side


def test_grpo_kwargs_dr_grpo_thinking_off_and_json_room():
    smoke = grpo_kwargs(smoke=True)
    assert smoke["loss_type"] == "dr_grpo"
    assert smoke["epsilon"] == 0.2
    assert smoke["epsilon_high"] == 1.0
    assert smoke["num_generations"] == 2
    assert smoke["max_steps"] == RLVR_SMOKE_MAX_STEPS
    assert smoke["max_completion_length"] >= 256
    assert smoke["remove_unused_columns"] is False
    full = grpo_kwargs(smoke=False, iters=50, group_size=2)
    assert full["max_steps"] == 50
    assert full["scale_rewards"] is False


def test_grpo_trainer_kwargs_drops_load_in_4bit():
    kw = grpo_kwargs(smoke=True)
    slim = grpo_trainer_kwargs(kw, {"loss_type", "epsilon", "output_dir"})
    assert "load_in_4bit" not in slim
    assert slim["loss_type"] == "dr_grpo"


def test_rlvr_records_reject_sft_traces():
    blob = json.dumps({"assistant_json": "{}", "prompt": []}).encode()
    try:
        rlvr_records_from_bytes(blob)
    except ValueError as e:
        assert "SFT" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_rlvr_records_empty_is_dummy_prompts():
    recs = rlvr_records_from_bytes(b"")
    assert len(recs) >= 2
    for rec in recs:
        assert "assistant" not in [m["role"] for m in rec["prompt"]]
        assert rec["expected_verdict"]
        assert len(rec["images"]) == 2



def test_grpo_kwargs_dynamic_sampling_and_group_8():
    full = grpo_kwargs(smoke=False, iters=50, group_size=8, dynamic_sampling=True)
    assert full["num_generations"] == 8
    assert full["per_device_train_batch_size"] == 8
    assert full["use_dynamic_sampling"] is True
    smoke = grpo_kwargs(smoke=True, dynamic_sampling=True)
    assert smoke["num_generations"] == 2



def test_rlvr_full_thumbs_match_eval_not_smoke():
    assert rlvr_image_side(True) == SMOKE_IMAGE_MAX_SIDE
    assert rlvr_image_side(False) == IMAGE_MAX_SIDE
    assert IMAGE_MAX_SIDE == 384
