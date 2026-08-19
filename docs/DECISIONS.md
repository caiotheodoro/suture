# Suture — Decision Log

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

## 2026-08-19 — P1 — Mailing/risk address copied, not a 14th class
- Decision: Binder and Policy gain `mailing_address` and `risk_address`
  (default `""` so old JSONL still loads). The generator always copies both
  onto the issued policy. `verify` does not compare them. No 14th
  DiscrepancyType.
- Rationale: CONTRACTS.md §3 already lists mailing/risk address as parties
  fields, but §2 locks the 13-class taxonomy. Address transcription noise
  belongs in PNG decoys/OCR, not a new oracle class. Inventing
  `ADDRESS_MISMATCH` would break the fixed contract and every downstream
  scorer/eval prompt.
- Evidence: `test_address_mismatch_is_not_a_discrepancy`;
  `test_old_jsonl_loads_new_fields_with_defaults`; generator copy test.
- Alternatives rejected: (a) a 14th class for address diffs — forbidden by
  CONTRACTS.md; (b) omitting the fields — would leave the §3 ontology
  incomplete vs ACORD 125 mailing vs premises; (c) flagging address diffs
  as NAMED_INSURED — overloads that HIGH class.

## 2026-08-19 — P1 — Public ISO form catalog
- Decision: Replace placeholder form numbers with the public ISO commercial
  lines ids documented in `docs/corpus/iso-aais-acord.md`. Drop CP 00 01,
  GL 04 02, EB 00 01; replace EB with EB 00 20; FORM_ADDED payload is
  CG 21 47 (easy) or a similar form number (hard). Coverage keys unchanged.
- Rationale: P0 noted the catalog was a scaffold. Wrong ids would teach the
  model phantom forms. Public ISO numbering is what appears on real
  schedules; enough forms remain that FORM_MISSING / FORM_ADDED stay
  reachable.
- Evidence: sources in `docs/corpus/iso-aais-acord.md` (QuoteSweep ISO
  commercial-lines list, IRMI CP 00 10 / commercial property coverage
  forms, public ISO CP program overviews citing IL 00 17 / CP 10 30);
  `test_forms_are_public_iso_ids`; `test_every_discrepancy_type_reachable`.
- Alternatives rejected: (a) keep P0 placeholders "because tests pass" —
  poisons the oracle substrate; (b) mix AAIS ids into the same pool —
  two numbering systems on one schedule without an edition story;
  (c) license/paywalled ISO text as the corpus — out of scope, we only
  need public form *names and numbers*.
