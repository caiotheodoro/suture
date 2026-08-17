"""Model-output contract + parser for Policyforge (camelCase)."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field


class DiscrepancyOut(BaseModel):
    type: str
    severity: str
    field: str = ""
    underwriting_value: str = ""
    policy_value: str = ""
    citation: str = ""
    correction: str = ""


class VerdictOut(BaseModel):
    verdict: str
    discrepancies: list[DiscrepancyOut] = Field(default_factory=list)


SYSTEM_PROMPT = (
    "You are an insurance policy-issuance QC reviewer. Given the underwriting "
    "binder and the issued policy documents, emit JSON {\"verdict\": "
    "\"PASS\"|\"FLAG\", \"discrepancies\": [{type, severity, field, "
    "underwriting_value, policy_value, citation, correction}]}. "
    "Emit only the JSON."
)

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse(raw: str) -> VerdictOut | None:
    if not raw:
        return None
    m = _JSON_RE.search(raw)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        return VerdictOut.model_validate(data)
    except Exception:
        return None