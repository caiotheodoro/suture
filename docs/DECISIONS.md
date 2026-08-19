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


## 2026-08-19 — P2 — Modal L4 always 4-bit QLoRA
- Decision: Primary GPU is Modal L4 24GB. `cloud/modal_train.py` always
  loads Qwen3.8-27B in 4-bit NF4 and delegates to `suture_model.train`.
  Smoke stays quantized (`load_in_4bit=not smoke` is forbidden — bf16 27B
  VL OOMs on L4). Two page images are thumbnailed to 256px (smoke) / 384px
  (full). `enable_thinking=False`. SFT loss is `nll`. LoRA r=8 for smoke,
  r=32 otherwise. A100 is GCP spot fallback for longer marathons, not
  required for smoke or a first SFT.
- Rationale: specula already validated DeltaNet QLoRA on this exact L4
  SKU; two images cost more vision tokens than specula's one label, so
  thumbs are tighter. Thinking tokens ate GRPO completions in specula
  (recall 0.000).
- Evidence: `test_l4_trainer_kwargs_disable_thinking_and_nll`,
  `test_make_dataset_thumbnails_for_l4`, `test_modal_never_trains_on_empty_list`,
  `test_modal_uses_l4_string_gpu`. Seed-777 n=1000, 739 FLAG, train overlap 0.
- Alternatives rejected: (a) bf16 smoke "to test the real model" — OOM;
  (b) A100-only — burns GCP quota the L4 credit already covers for smoke;
  (c) empty `train_dataset=[]` placeholder — the P0 bug this replaces.
