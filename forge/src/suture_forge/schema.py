"""Suture canonical model. Mirrors CONTRACTS.md §1–§2.

A task is a Binder (what the underwriter agreed) + a Policy (what was issued).
The oracle diffs them; the generator derives the policy from the binder and
injects N discrepancies, then runs the self-check gate.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Severity(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


SEVERITY_WEIGHTS: dict[Severity, float] = {
    Severity.HIGH: 1.0,
    Severity.MEDIUM: 0.6,
    Severity.LOW: 0.3,
}


class DiscrepancyType(str, Enum):
    COVERAGE_MISSING = "COVERAGE_MISSING"
    FORM_MISSING = "FORM_MISSING"
    AI_MISSING = "AI_MISSING"
    PERIOD_MISMATCH = "PERIOD_MISMATCH"
    NAMED_INSURED = "NAMED_INSURED"
    LIMIT_LOWER = "LIMIT_LOWER"
    DEDUCTIBLE_HIGHER = "DEDUCTIBLE_HIGHER"
    PREMIUM_MISMATCH = "PREMIUM_MISMATCH"
    COVERAGE_ADDED = "COVERAGE_ADDED"
    FORM_ADDED = "FORM_ADDED"
    AI_ADDED = "AI_ADDED"
    LIMIT_HIGHER = "LIMIT_HIGHER"
    DEDUCTIBLE_LOWER = "DEDUCTIBLE_LOWER"


DISCREPANCY_WEIGHTS: dict[DiscrepancyType, float] = {
    DiscrepancyType.COVERAGE_MISSING: 1.0,
    DiscrepancyType.FORM_MISSING: 1.0,
    DiscrepancyType.AI_MISSING: 1.0,
    DiscrepancyType.PERIOD_MISMATCH: 1.0,
    DiscrepancyType.NAMED_INSURED: 1.0,
    DiscrepancyType.LIMIT_LOWER: 0.6,
    DiscrepancyType.DEDUCTIBLE_HIGHER: 0.6,
    DiscrepancyType.PREMIUM_MISMATCH: 0.6,
    DiscrepancyType.COVERAGE_ADDED: 0.3,
    DiscrepancyType.FORM_ADDED: 0.3,
    DiscrepancyType.AI_ADDED: 0.3,
    DiscrepancyType.LIMIT_HIGHER: 0.3,
    DiscrepancyType.DEDUCTIBLE_LOWER: 0.3,
}

# CONTRACTS §2 HIGH classes (caught requires type + severity).
HIGH_TYPES: frozenset[DiscrepancyType] = frozenset({
    DiscrepancyType.COVERAGE_MISSING,
    DiscrepancyType.FORM_MISSING,
    DiscrepancyType.AI_MISSING,
    DiscrepancyType.PERIOD_MISMATCH,
    DiscrepancyType.NAMED_INSURED,
})


class Coverage(BaseModel):
    limit: float
    deductible: float


class Binder(BaseModel):
    named_insured: str
    additional_insureds: list[str] = Field(default_factory=list)
    effective_date: str
    expiration_date: str
    coverages: dict[str, Coverage] = Field(default_factory=dict)
    forms: list[str] = Field(default_factory=list)
    premium: float
    mailing_address: str = ""
    risk_address: str = ""


class Policy(BaseModel):
    named_insured: str
    additional_insureds: list[str] = Field(default_factory=list)
    effective_date: str
    expiration_date: str
    coverages: dict[str, Coverage] = Field(default_factory=dict)
    forms: list[str] = Field(default_factory=list)
    premium: float
    mailing_address: str = ""
    risk_address: str = ""


class Discrepancy(BaseModel):
    type: DiscrepancyType
    severity: Severity
    field: str
    underwriting_value: str
    policy_value: str
    citation: str
    correction: str


class Verdict(BaseModel):
    verdict: str  # "PASS" | "FLAG"
    discrepancies: list[Discrepancy] = Field(default_factory=list)


class Task(BaseModel):
    task_id: str
    seed: int
    binder: Binder
    policy: Policy
    image_binder_sha256: str
    image_policy_sha256: str
    expected: Verdict
    signature: str
    difficulty: float = 0.5
