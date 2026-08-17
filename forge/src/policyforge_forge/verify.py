"""Policyforge verifier-as-oracle: deterministic diff of binder vs policy.

Sources for P1: ISO/AAIS form catalog, ACORD field definitions, declarations
anatomy. The oracle emits the exact discrepancy set between the agreed
underwriting terms and the issued policy.

"""

from __future__ import annotations

from .schema import (
    Binder,
    Discrepancy,
    DiscrepancyType,
    Policy,
    Severity,
    Verdict,
)


def _flag(t: DiscrepancyType, field: str, uw: str, pol: str,
          correction: str, citation: str = "") -> Discrepancy:
    sev = {DiscrepancyType.COVERAGE_MISSING: Severity.HIGH,
           DiscrepancyType.FORM_MISSING: Severity.HIGH,
           DiscrepancyType.AI_MISSING: Severity.HIGH,
           DiscrepancyType.PERIOD_MISMATCH: Severity.HIGH,
           DiscrepancyType.NAMED_INSURED: Severity.HIGH,
           DiscrepancyType.LIMIT_LOWER: Severity.MEDIUM,
           DiscrepancyType.DEDUCTIBLE_HIGHER: Severity.MEDIUM,
           DiscrepancyType.PREMIUM_MISMATCH: Severity.MEDIUM,
           DiscrepancyType.COVERAGE_ADDED: Severity.LOW,
           DiscrepancyType.FORM_ADDED: Severity.LOW,
           DiscrepancyType.AI_ADDED: Severity.LOW,
           DiscrepancyType.LIMIT_HIGHER: Severity.LOW,
           DiscrepancyType.DEDUCTIBLE_LOWER: Severity.LOW}[t]
    return Discrepancy(type=t, severity=sev, field=field,
                       underwriting_value=uw, policy_value=pol,
                       citation=citation, correction=correction)


def verify(binder: Binder, policy: Policy) -> Verdict:
    out: list[Discrepancy] = []

    if policy.named_insured != binder.named_insured:
        out.append(_flag(DiscrepancyType.NAMED_INSURED, "NAMED_INSURED",
                         binder.named_insured, policy.named_insured,
                         "issue policy to the agreed named insured",
                         "Declarations / Binder"))
    if policy.effective_date != binder.effective_date:
        out.append(_flag(DiscrepancyType.PERIOD_MISMATCH, "PERIOD.EFFECTIVE",
                         binder.effective_date, policy.effective_date,
                         "match the agreed effective date", "Declarations"))
    if policy.expiration_date != binder.expiration_date:
        out.append(_flag(DiscrepancyType.PERIOD_MISMATCH, "PERIOD.EXPIRATION",
                         binder.expiration_date, policy.expiration_date,
                         "match the agreed expiration date", "Declarations"))
    if abs(policy.premium - binder.premium) > 1e-6:
        out.append(_flag(DiscrepancyType.PREMIUM_MISMATCH, "PREMIUM",
                         f"{binder.premium:g}", f"{policy.premium:g}",
                         "charge the quoted premium", "Declarations"))

    for ai in binder.additional_insureds:
        if ai not in policy.additional_insureds:
            out.append(_flag(DiscrepancyType.AI_MISSING, f"AI.{ai}",
                             "listed", "missing", f"add additional insured {ai}"))
    for ai in policy.additional_insureds:
        if ai not in binder.additional_insureds:
            out.append(_flag(DiscrepancyType.AI_ADDED, f"AI.{ai}",
                             "not listed", "added", f"remove unagreed additional insured {ai}"))

    for cov, bc in binder.coverages.items():
        if cov not in policy.coverages:
            out.append(_flag(DiscrepancyType.COVERAGE_MISSING, f"COVERAGE.{cov}",
                             "agreed", "missing", f"issue coverage {cov}",
                             "Declarations / Coverage Schedule"))
            continue
        pc = policy.coverages[cov]
        if pc.limit < bc.limit - 1e-6:
            out.append(_flag(DiscrepancyType.LIMIT_LOWER, f"COVERAGE.{cov}.LIMIT",
                             f"{bc.limit:g}", f"{pc.limit:g}",
                             f"issue the agreed {cov} limit"))
        elif pc.limit > bc.limit + 1e-6:
            out.append(_flag(DiscrepancyType.LIMIT_HIGHER, f"COVERAGE.{cov}.LIMIT",
                             f"{bc.limit:g}", f"{pc.limit:g}",
                             f"issue the agreed {cov} limit"))
        if pc.deductible > bc.deductible + 1e-6:
            out.append(_flag(DiscrepancyType.DEDUCTIBLE_HIGHER, f"COVERAGE.{cov}.DEDUCTIBLE",
                             f"{bc.deductible:g}", f"{pc.deductible:g}",
                             f"issue the agreed {cov} deductible"))
        elif pc.deductible < bc.deductible - 1e-6:
            out.append(_flag(DiscrepancyType.DEDUCTIBLE_LOWER, f"COVERAGE.{cov}.DEDUCTIBLE",
                             f"{bc.deductible:g}", f"{pc.deductible:g}",
                             f"issue the agreed {cov} deductible"))
    for cov in policy.coverages:
        if cov not in binder.coverages:
            out.append(_flag(DiscrepancyType.COVERAGE_ADDED, f"COVERAGE.{cov}",
                             "not agreed", "added", f"remove unagreed coverage {cov}"))

    for f in binder.forms:
        if f not in policy.forms:
            out.append(_flag(DiscrepancyType.FORM_MISSING, f"FORM.{f}",
                             "agreed", "missing", f"attach form {f}",
                             "Forms Schedule"))
    for f in policy.forms:
        if f not in binder.forms:
            out.append(_flag(DiscrepancyType.FORM_ADDED, f"FORM.{f}",
                             "not agreed", "added", f"remove unagreed form {f}"))

    return Verdict(verdict="PASS" if not out else "FLAG", discrepancies=out)


def types_of(verdict: Verdict) -> set[DiscrepancyType]:
    return {d.type for d in verdict.discrepancies}


def oracle_gate(binder: Binder, policy: Policy,
                injected: set[DiscrepancyType]) -> bool:
    return types_of(verify(binder, policy)) == injected