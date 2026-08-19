"""Guardrails for Modal parse-rate eval (no GPU)."""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_EVAL = (_ROOT / "cloud" / "modal_eval.py").read_text()


def test_modal_eval_is_parse_rate_not_train():
    assert "run_benchmark" in _EVAL
    assert 'gpu="L4"' in _EVAL
    assert "sft-vl" in _EVAL
    assert "train_dataset" not in _EVAL
    assert "AdapterProvider" in _EVAL
