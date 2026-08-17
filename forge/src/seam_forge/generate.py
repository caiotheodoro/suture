"""Seeded binder/policy generator with discrepancy injection + oracle gate.

Derives a consistent policy from the binder, injects N discrepancies into the
policy fields, renders both to images, and emits a Task with a contamination
signature. See CONTRACTS.md §3–§5.
"""

from __future__ import annotations

import hashlib
import io
import json
import random

from PIL import Image, ImageDraw, ImageFont

from .schema import (
    Binder,
    Coverage,
    DiscrepancyType,
    Policy,
    Task,
    Verdict,
)
from .verify import oracle_gate, verify

COVERAGES = {
    "property": (250_000.0, 1_000.0),
    "general_liability": (1_000_000.0, 0.0),
    "auto": (500_000.0, 500.0),
    "inland_marine": (100_000.0, 250.0),
    "crime": (50_000.0, 500.0),
    "equipment_breakdown": (200_000.0, 2_500.0),
    "umbrella": (2_000_000.0, 10_000.0),
}
FORMS = ["CP 00 01", "CP 00 10", "CP 10 30", "IL 00 17", "CG 00 01",
         "CA 00 01", "CM 00 01", "EB 00 01", "GL 04 02"]
ALL = list(DiscrepancyType)


def _copy_binder(b: Binder) -> Policy:
    return Policy(
        named_insured=b.named_insured,
        additional_insureds=list(b.additional_insureds),
        effective_date=b.effective_date,
        expiration_date=b.expiration_date,
        coverages={k: Coverage(limit=c.limit, deductible=c.deductible)
                   for k, c in b.coverages.items()},
        forms=list(b.forms),
        premium=b.premium,
    )


def generate_pair(rng: random.Random,
                  injections: list[DiscrepancyType] | None = None,
                  difficulty: float = 0.5):
    """Generate a (binder, policy) that fires exactly the injected types."""
    if injections is None:
        injections = []
    names = ["Acme Distribution LLC", "Northwind Manufacturing",
             "BluePeak Retail Inc", "Harbor Logistics Co"]
    binder = Binder(
        named_insured=rng.choice(names),
        additional_insureds=rng.sample(["Holding Corp", "Riverside RE", "Portside RE"],
                                       k=rng.randint(0, 2)),
        effective_date="2026-09-01",
        expiration_date="2027-09-01",
        coverages={},
        forms=rng.sample(FORMS, k=rng.randint(3, 5)),
        premium=rng.choice([4500, 6800, 9200, 12400]),
    )
    for cov, (lim, ded) in COVERAGES.items():
        if rng.random() < 0.8:
            binder.coverages[cov] = Coverage(limit=lim, deductible=ded)

    policy = _copy_binder(binder)
    inj = set(injections)

    if DiscrepancyType.NAMED_INSURED in inj:
        policy.named_insured = binder.named_insured + " (dba Old Name)"
    if DiscrepancyType.PERIOD_MISMATCH in inj:
        policy.effective_date = "2026-09-15"
    if DiscrepancyType.PREMIUM_MISMATCH in inj:
        policy.premium = round(binder.premium * 1.1, 2)
    if DiscrepancyType.AI_MISSING in inj and binder.additional_insureds:
        policy.additional_insureds = binder.additional_insureds[1:]
    elif DiscrepancyType.AI_MISSING in inj:
        policy.additional_insureds = []
    if DiscrepancyType.AI_ADDED in inj:
        policy.additional_insureds.append("Unexpected RE")
    if DiscrepancyType.COVERAGE_MISSING in inj and binder.coverages:
        cov = next(iter(binder.coverages))
        del policy.coverages[cov]
    if DiscrepancyType.COVERAGE_ADDED in inj:
        policy.coverages["windstorm"] = Coverage(limit=100_000, deductible=1_000)
    if DiscrepancyType.FORM_MISSING in inj and binder.forms:
        policy.forms = binder.forms[1:]
    elif DiscrepancyType.FORM_MISSING in inj:
        policy.forms = []
    if DiscrepancyType.FORM_ADDED in inj:
        policy.forms.append("GL 21 05")
    if DiscrepancyType.LIMIT_LOWER in inj:
        common = set(binder.coverages) & set(policy.coverages)
        if common:
            cov = next(iter(common))
            policy.coverages[cov].limit = round(binder.coverages[cov].limit * 0.8)
    if DiscrepancyType.LIMIT_HIGHER in inj:
        common = set(binder.coverages) & set(policy.coverages)
        if common:
            cov = next(iter(common))
            policy.coverages[cov].limit = round(binder.coverages[cov].limit * 1.2)
    if DiscrepancyType.DEDUCTIBLE_HIGHER in inj:
        common = set(binder.coverages) & set(policy.coverages)
        if common:
            cov = next(iter(common))
            policy.coverages[cov].deductible = round(binder.coverages[cov].deductible * 2)
    if DiscrepancyType.DEDUCTIBLE_LOWER in inj:
        common = set(binder.coverages) & set(policy.coverages)
        if common:
            cov = next(iter(common))
            policy.coverages[cov].deductible = round(binder.coverages[cov].deductible / 2, 2)

    return binder, policy, inj


def task(rng: random.Random, seed: int, n_discrepancies: int = 1,
         difficulty: float = 0.5, max_tries: int = 12) -> Task:
    for _ in range(max_tries):
        inj = [DiscrepancyType(rng.choice(ALL)) for _ in range(n_discrepancies)]
        binder, policy, injected = generate_pair(rng, inj, difficulty)
        if oracle_gate(binder, policy, injected):
            img_b = render_doc(binder, "BINDER")
            img_p = render_doc(policy, "POLICY")
            return Task(
                task_id=f"pol-{seed}-{rng.randint(0, 10**9):09d}",
                seed=seed, binder=binder, policy=policy,
                image_binder_sha256=hashlib.sha256(img_b).hexdigest(),
                image_policy_sha256=hashlib.sha256(img_p).hexdigest(),
                expected=verify(binder, policy),
                signature=signature(binder, policy),
            )
    raise RuntimeError(f"oracle gate failed n_discrepancies={n_discrepancies}")


def signature(binder: Binder, policy: Policy) -> str:
    data = {"binder": binder.model_dump(mode="json"),
            "policy": policy.model_dump(mode="json")}
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def render_doc(obj: Binder | Policy, title: str) -> bytes:
    img = Image.new("RGB", (640, 880), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=14)
    y = 20
    d.text((20, y), title, fill="black", font=font); y += 24
    d.text((20, y), f"Named insured: {obj.named_insured}", fill="black", font=small); y += 18
    d.text((20, y), f"Period: {obj.effective_date} - {obj.expiration_date}", fill="black", font=small); y += 18
    d.text((20, y), f"Premium: {obj.premium:g}", fill="black", font=small); y += 22
    d.text((20, y), "Coverages:", fill="black", font=small); y += 16
    for cov, c in obj.coverages.items():
        d.text((24, y), f"{cov}: limit {c.limit:g} / ded {c.deductible:g}", fill="black", font=small); y += 16
    y += 6
    d.text((20, y), "Forms:", fill="black", font=small); y += 16
    for f in obj.forms:
        d.text((24, y), f, fill="black", font=small); y += 14
    y += 6
    for ai in obj.additional_insureds:
        d.text((20, y), f"AI: {ai}", fill="black", font=small); y += 14
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()