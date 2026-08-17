# Policyforge — Decision Log

Append entries as decisions are made (format below). Contract defaults from
CONTRACTS.md are fixed; revise only with measured evidence.

## Format

```
## YYYY-MM-DD — <study id> — <title>
- Decision: ...
- Rationale: ...
- Evidence: ...
- Alternatives rejected: ...
```

---

## 2026-08-17 — P0 — Base model + cloud
- Decision: Qwen3.8-27B (Apache-2.0, VL, 262k ctx) QLoRA 4-bit on Modal L4
  (primary, $30/mo) with GCP `your-gcp-project` spot fallback.
- Rationale: policy docs are scanned/PDF — multimodal input is native;
  28B dense fits L4 24GB in 4-bit; shared stack across the four repos.
- Evidence: HF model card; Modal token verified; GCP Compute API enabled.

## 2026-08-17 — P0 — Oracle: binder-vs-policy diff with closed taxonomy
- Decision: oracle = deterministic diff of structured Binder vs Policy terms
  over a closed discrepancy taxonomy (13 classes, weights in CONTRACTS §2).
  Generator derives policy from binder and injects N discrepancies; the
  self-check gate requires oracle == injected set.
- Rationale: closed-world document-consistency task; exact-match reward is
  the ideal RLVR regime; mirrors the proven reconciliation recipe.
- Evidence: forge tests (5 green; every discrepancy type reachable).

## 2026-08-17 — P0 — Term ontology pending ISO/AAIS/ACORD verification
- Decision: coverage set, form catalog, and field definitions are scaffold
  placeholders; P1 re-verifies against public ISO/AAIS/ACORD references
  before dataset generation.
- Rationale: ontology accuracy is the oracle's substrate; wrong forms would
  silently poison the diff.
- Evidence: forge/schema.py + verify.py.