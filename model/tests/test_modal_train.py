"""Guardrails for the Modal L4 entrypoint (no GPU required)."""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_MODAL = (_ROOT / "cloud" / "modal_train.py").read_text()


def test_modal_never_trains_on_empty_list():
    assert "train_dataset=[]" not in _MODAL
    assert "suture_model.train" in _MODAL


def test_modal_uses_l4_string_gpu():
    assert 'gpu="L4"' in _MODAL
    assert "modal.gpu.L4" not in _MODAL


def test_dockerfile_is_qlora_sft_not_compile_from_source():
    df = (_ROOT / "cloud" / "Dockerfile").read_text()
    pip_lines = "\n".join(
        ln for ln in df.splitlines() if not ln.lstrip().startswith("#")
    )
    assert "flash-attn" not in pip_lines
    assert "unsloth" not in pip_lines
    assert "vllm" not in pip_lines
    assert "torchvision" in pip_lines
    assert "pydantic" in pip_lines
