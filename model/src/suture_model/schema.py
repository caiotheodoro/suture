"""Model-output contract + parser for Suture (camelCase)."""

from __future__ import annotations

import json
import logging
import re

from pydantic import BaseModel, Field

_log = logging.getLogger(__name__)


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


DISCREPANCY_TYPE_IDS = (
    "COVERAGE_MISSING",
    "FORM_MISSING",
    "AI_MISSING",
    "PERIOD_MISMATCH",
    "NAMED_INSURED",
    "LIMIT_LOWER",
    "DEDUCTIBLE_HIGHER",
    "PREMIUM_MISMATCH",
    "COVERAGE_ADDED",
    "FORM_ADDED",
    "AI_ADDED",
    "LIMIT_HIGHER",
    "DEDUCTIBLE_LOWER",
)
SEVERITY_IDS = ("HIGH", "MEDIUM", "LOW")

SYSTEM_PROMPT = (
    "You are an insurance policy-issuance QC reviewer. Given the underwriting "
    "binder and the issued policy documents, emit JSON {\"verdict\": "
    "\"PASS\"|\"FLAG\", \"discrepancies\": [{type, severity, field, "
    "underwriting_value, policy_value, citation, correction}]}. "
    "type must be one of: " + ", ".join(DISCREPANCY_TYPE_IDS) + ". "
    "severity must be one of: " + ", ".join(SEVERITY_IDS) + ". "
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


def to_forge_verdict(raw: str):
    """Raw model text -> forge Verdict, or None if unparseable.

    Unrecognized type/severity strings are dropped, not a parse miss.
    """
    out = parse(raw)
    if out is None:
        return None
    from suture_forge.schema import Discrepancy, DiscrepancyType, Severity, Verdict

    discrepancies = []
    for d in out.discrepancies:
        try:
            discrepancies.append(Discrepancy(
                type=DiscrepancyType(d.type),
                severity=Severity(d.severity),
                field=d.field,
                underwriting_value=d.underwriting_value,
                policy_value=d.policy_value,
                citation=d.citation,
                correction=d.correction,
            ))
        except ValueError:
            _log.warning("dropping un-normalizable discrepancy type=%r severity=%r",
                         d.type, d.severity)
            continue
    verdict = out.verdict if out.verdict in ("PASS", "FLAG") else "FLAG"
    return Verdict(verdict=verdict, discrepancies=discrepancies)
