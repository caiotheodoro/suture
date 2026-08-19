"""RLVR reward: raw completion -> forge oracle scalar. CPU-only."""

from __future__ import annotations

from suture_forge.schema import Verdict
from suture_forge.score import score_predictions

from .schema import to_forge_verdict

_LOGGED_SAMPLE = False
_FP_PENALTY = 0.3
_VERDICT_BONUS = 0.2
_UNPARSEABLE = -1.0


def _completion_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if not isinstance(completion, list):
        return str(completion)
    parts: list[str] = []
    for msg in completion:
        if isinstance(msg, str):
            parts.append(msg)
            continue
        if not isinstance(msg, dict):
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict):
                    parts.append(part.get("text") or "")
    return "".join(parts)


def rlvr_reward(raw_completion: str, expected: Verdict) -> float:
    predicted = to_forge_verdict(raw_completion)
    r = score_predictions(expected, predicted)
    if not r["parsed"]:
        return _UNPARSEABLE
    verdict_ok = predicted is not None and predicted.verdict == expected.verdict
    if r["total"] == 0.0:
        return (1.0 if verdict_ok else -1.0) - _FP_PENALTY * r["fp"]
    if r["caught"] == 0.0:
        # Empty PASS/FLAG on a FLAG task scored -0.2/+0.2; constant PASS won.
        return _UNPARSEABLE - _FP_PENALTY * r["fp"]
    recall = r["caught"] / r["total"]
    bonus = _VERDICT_BONUS if verdict_ok else -_VERDICT_BONUS
    return recall - _FP_PENALTY * r["fp"] + bonus


def oracle_reward_func(completions: list, expected_verdict: list[str],
                       **kwargs) -> list[float]:
    """TRL GRPOTrainer reward_funcs callable."""
    global _LOGGED_SAMPLE
    out = []
    for completion, exp_json in zip(completions, expected_verdict):
        text = _completion_text(completion)
        if not _LOGGED_SAMPLE:
            print("RLVR sample completion:", repr(text[:400]), flush=True)
            _LOGGED_SAMPLE = True
        expected = Verdict.model_validate_json(exp_json)
        out.append(rlvr_reward(text, expected))
    return out
