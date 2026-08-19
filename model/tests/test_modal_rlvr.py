"""Guardrails for Modal GRPO entry (no GPU)."""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_RLVR = (_ROOT / "cloud" / "modal_rlvr.py").read_text()


def test_modal_rlvr_is_grpo_not_sft():
    assert "run_grpo" in _RLVR
    assert 'gpu="L4"' in _RLVR
    assert "sft-vl" in _RLVR
    assert "train_dataset=[]" not in _RLVR
