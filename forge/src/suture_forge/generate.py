"""Seeded binder/policy generator with discrepancy injection + oracle gate.

Derives a consistent policy from the binder, injects N discrepancies into the
policy fields, renders both to images, and emits a Task with a contamination
signature. See CONTRACTS.md §3–§5.

Difficulty (CONTRACTS.md §4) steers generation: PNG-only decoy rephrasings,
near-miss limit/form diffs at difficulty >= 0.6, and OCR/scan noise on the
rendered image. Addresses are always copied binder → policy (not a 14th class).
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

# Public ISO catalog — see docs/corpus/iso-aais-acord.md. Dropped nonstandard
# CP 00 01, GL 04 02, EB 00 01. FORM_ADDED uses CG 21 47 (not in this pool).
FORMS = [
    "CP 00 10",  # Building and Personal Property Coverage Form
    "CP 10 30",  # Causes of Loss — Special Form
    "IL 00 17",  # Common Policy Conditions
    "CG 00 01",  # Commercial General Liability Coverage Form
    "CA 00 01",  # Business Auto Coverage Form
    "CM 00 01",  # Commercial Inland Marine Conditions
    "CR 00 21",  # Commercial Crime Coverage Form (Discovery)
    "CU 00 01",  # Commercial Liability Umbrella Coverage Form
    "EB 00 20",  # Equipment Breakdown Protection Coverage Form
]
ALL = list(DiscrepancyType)

ADDRESSES = [
    "100 Main St, Springfield, IL 62701",
    "500 Harbor Blvd, Oakland, CA 94607",
    "22 Pine Ridge Rd, Denver, CO 80202",
    "9 Canal St, New Orleans, LA 70130",
]

# Easy FORM_ADDED: real ISO endorsement not in the binder sample pool.
EASY_ADDED_FORM = "CG 21 47"  # Employment-Related Practices Exclusion
# Near-miss counterparts (similar form numbers); not in FORMS so they can be added.
SIMILAR_FORMS = [
    ("CP 00 10", "CP 00 17"),  # BPP vs Condominium Association
    ("CP 10 30", "CP 10 20"),  # Special vs Broad causes of loss
    ("CG 00 01", "CG 00 02"),  # occurrence CGL vs claims-made CGL
    ("CA 00 01", "CA 00 05"),  # Business Auto vs Garage
    ("IL 00 17", "IL 00 21"),  # Common Policy Conditions vs Nuclear Energy Exclusion
]

# PNG-only aliases; structured coverage keys stay canonical.
DECOY_ALIASES = {
    "general_liability": "CGL",
    "property": "BPP",
    "auto": "business auto",
    "inland_marine": "IM floater",
    "crime": "employee dishonesty",
    "equipment_breakdown": "boiler and machinery",
    "umbrella": "excess liability",
}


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
        mailing_address=b.mailing_address,
        risk_address=b.risk_address,
    )


def _limit_mult(difficulty: float, lower: bool) -> float:
    if difficulty >= 0.6:
        return 0.95 if lower else 1.05
    return 0.8 if lower else 1.2


def _form_to_add(binder_forms: list[str], difficulty: float) -> str:
    if difficulty >= 0.6:
        for src, dst in SIMILAR_FORMS:
            if src in binder_forms and dst not in binder_forms:
                return dst
    return EASY_ADDED_FORM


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
        mailing_address=rng.choice(ADDRESSES),
        risk_address=rng.choice(ADDRESSES),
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
        add = _form_to_add(binder.forms, difficulty)
        if add not in policy.forms:
            policy.forms.append(add)
    if DiscrepancyType.LIMIT_LOWER in inj:
        common = set(binder.coverages) & set(policy.coverages)
        if common:
            cov = next(iter(common))
            policy.coverages[cov].limit = round(
                binder.coverages[cov].limit * _limit_mult(difficulty, True))
    if DiscrepancyType.LIMIT_HIGHER in inj:
        common = set(binder.coverages) & set(policy.coverages)
        if common:
            cov = next(iter(common))
            policy.coverages[cov].limit = round(
                binder.coverages[cov].limit * _limit_mult(difficulty, False))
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


def choose_injections(rng: random.Random, n_discrepancies: int,
                      boost_types: tuple | list = (),
                      boost_frac: float = 0.0) -> list[DiscrepancyType]:
    """Uniform over ALL, or force one boosted type with probability boost_frac."""
    if n_discrepancies <= 0:
        return []
    boosted = list(boost_types)
    if boosted and rng.random() < boost_frac:
        inj = [rng.choice(boosted)]
        while len(inj) < n_discrepancies:
            inj.append(DiscrepancyType(rng.choice(ALL)))
        return inj
    return [DiscrepancyType(rng.choice(ALL)) for _ in range(n_discrepancies)]


def task(rng: random.Random, seed: int, n_discrepancies: int = 1,
         difficulty: float = 0.5, max_tries: int = 12,
         boost_types: tuple | list = (), boost_frac: float = 0.0) -> Task:
    for _ in range(max_tries):
        inj = choose_injections(rng, n_discrepancies, boost_types, boost_frac)
        binder, policy, injected = generate_pair(rng, inj, difficulty)
        if oracle_gate(binder, policy, injected):
            task_id = f"pol-{seed}-{rng.randint(0, 10**9):09d}"
            img_b = render_doc(binder, "BINDER", difficulty, task_id)
            img_p = render_doc(policy, "POLICY", difficulty, task_id)
            return Task(
                task_id=task_id,
                seed=seed, binder=binder, policy=policy,
                image_binder_sha256=hashlib.sha256(img_b).hexdigest(),
                image_policy_sha256=hashlib.sha256(img_p).hexdigest(),
                expected=verify(binder, policy),
                signature=signature(binder, policy),
                difficulty=difficulty,
            )
    raise RuntimeError(f"oracle gate failed n_discrepancies={n_discrepancies}")


def signature(binder: Binder, policy: Policy) -> str:
    data = {"binder": binder.model_dump(mode="json"),
            "policy": policy.model_dump(mode="json")}
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _decoy_rng(task_id: str, difficulty: float, title: str) -> random.Random:
    seed = int(hashlib.sha256(
        f"{task_id}:{difficulty:.2f}:{title}:decoy".encode()).hexdigest()[:8], 16)
    return random.Random(seed)


def _doc_lines(obj: Binder | Policy, title: str, difficulty: float = 0.5,
               task_id: str = "") -> list[str]:
    """Plain-text lines drawn onto the PNG (decoys live here only)."""
    rng = _decoy_rng(task_id, difficulty, title)
    keys = list(obj.coverages)
    n = min(len(keys), round(difficulty * 3))
    alias = set(rng.sample(keys, k=n)) if n else set()
    lines = [title]
    lines.append(f"Named insured: {obj.named_insured}")
    if obj.mailing_address:
        lines.append(f"Mailing: {obj.mailing_address}")
    if obj.risk_address:
        lines.append(f"Risk: {obj.risk_address}")
    lines.append(f"Period: {obj.effective_date} - {obj.expiration_date}")
    lines.append(f"Premium: {obj.premium:g}")
    lines.append("Coverages:")
    for cov, c in obj.coverages.items():
        label = DECOY_ALIASES.get(cov, cov) if cov in alias else cov
        lines.append(f"{label}:")
        lines.append(f"  limit {c.limit:g}")
        lines.append(f"  deductible {c.deductible:g}")
    lines.append("Forms:")
    lines.extend(obj.forms)
    for ai in obj.additional_insureds:
        lines.append(f"AI: {ai}")
    return lines


def render_doc(obj: Binder | Policy, title: str, difficulty: float = 0.5,
               task_id: str = "") -> bytes:
    img = Image.new("RGB", (640, 880), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=14)
    y = 20
    for i, line in enumerate(_doc_lines(obj, title, difficulty, task_id)):
        numeric = line.strip().startswith("limit ") or line.strip().startswith("deductible ")
        use, step = (font, 22) if i == 0 or numeric else (small, 16)
        d.text((20, y), line, fill="black", font=use)
        y += step
    img = _augment_png(img, difficulty, task_id)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _augment_png(img: Image.Image, difficulty: float, task_id: str = "") -> Image.Image:
    """OCR-ish noise / rotation / glare, scaled by difficulty. Deterministic."""
    if difficulty < 0.25:
        return img
    seed = int(hashlib.sha256(
        f"{task_id}:{difficulty:.2f}".encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    angle = (difficulty - 0.25) * 10.0
    if rng.random() < 0.5:
        angle = -angle
    out = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor="white")
    px = out.load()
    w, h = out.size
    n = int(w * h * 0.008 * difficulty)
    for _ in range(n):
        x, y = rng.randrange(w), rng.randrange(h)
        jitter = rng.randint(-35, 35)
        r, g, b = px[x, y]
        px[x, y] = (
            max(0, min(255, r + jitter)),
            max(0, min(255, g + jitter)),
            max(0, min(255, b + jitter)),
        )
    fade = int(40 + 80 * difficulty)
    for i in range(min(80, w)):
        for j in range(min(80, h)):
            r, g, b = px[i, j]
            bump = int(fade * (1 - i / 80) * (1 - j / 80))
            px[i, j] = (min(255, r + bump), min(255, g + bump), min(255, b + bump))
    return out
