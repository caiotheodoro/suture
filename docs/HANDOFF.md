# Policyforge — Handoff

## Status (2026-08-17)
- **P0 scaffold**: README, CONTRACTS, forge (schema, diff oracle, generator,
  score, contamination, cli — 5 tests green), model, cloud, docs.
- **P1 pending**: re-verify coverage/form ontology against public ISO/AAIS/
  ACORD references; add decoy rephrasings + OCR-noise augmentation.
- **P2 pending**: golden benchmark (seed 777) + full pilot/split/leakprobe run.
- **P3+ pending**: dataset builder, QLoRA SFT on Modal, GRPO RLVR, head-to-head.

## Next actions
1. Pilot run + split + leakprobe (contract gate).
2. P1 ontology verification.
3. Smoke LoRA on Modal (DeltaNet tooling gate).

## Environment
- Modal profile `your-modal-profile`; gcloud you@example.com /
  your-gcp-project (Compute API on, GPU quota 1000).
- `make sync` then `make validate`.