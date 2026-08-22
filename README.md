# Suture

**Fine-tune a multimodal Qwen (default Qwen3-VL-8B-Instruct, Apache-2.0;
27B is opt-in) on Modal/GCP so it beats frontier models at insurance
policy-issuance QC.**

**Current (2026-08-21):** published adapter is QLoRA
`/checkpoints/sft-limithi/final`, also on Hugging Face as
[`caiotheodoro/suture-8b`](https://huggingface.co/caiotheodoro/suture-8b).
Seed-777 n=1000 (split-line render) severity-weighted recall **0.839** /
HIGH 0.893 / precision 0.870 / parse 1.0. LIMIT_LOWER 0.753 /
LIMIT_HIGHER 0.716 / DEDUCTIBLE_HIGHER 0.507. Prior restem 0.622 was old
one-line pixels; restem on this render is 0.634. This is a satisfactory
baseline, not the contract. CONTRACTS still wants 0.95. Numbers:
`docs/BENCHMARK.md`, `docs/HANDOFF.md`, `docs/MODEL_CARD.md`.

Two documents go in — the underwriting submission (ACORD binder / quote) and
the issued policy (declarations page + forms schedule) — and a structured
discrepancy report comes out: every term that changed between what the
underwriter agreed and what the carrier issued, with severity and citation.

Second of four parallel repos (`specula`, `suture`, `plumb`,
`habeas`) on one shared methodology (`docs/methodology.md`): seeded synthetic
generator + deterministic verifier-as-oracle + RLVR, the recipe that made a
1.7B LoRA beat a frontier model (ReconForge). Independent repo — operable in
parallel with the others.

## Why this niche

- **Closed-world document-consistency task.** The universe of policy terms is
  a finite ontology (ISO/AAIS forms, ACORD fields, declarations anatomy). No
  negotiation, no case law, no subjective percentages — the highest
  automation ceiling of the insurance candidates.
- **Strongest RLVR oracle.** Generate binder → render consistent policy →
  inject N known discrepancies → ground truth is the *exact* discrepancy set.
  Reward = exact-match F1 (recall of injected errors − hallucinated-flag
  penalty). Dense, deterministic, infinite data.
- **Zero dedicated LLM competition** (research-verified): carriers still QC
  issuance manually or with rule-based checks inside Guidewire/Duck Creek.
  Every issuance is QC'd; errors drive premium leakage, E&O claims, coverage
  disputes, reissuance cost (~1–5% error rate, $50–200/policy QC).
- **Framing:** internal audit/QC tool, human sign-off — not a coverage
  opinion.

## The process (end-to-end, fully automatable)

1. Intake: underwriting submission (binder, quote, endorsement requests,
   underwriter notes) + issued policy (declarations page + forms schedule).
2. Extract both into a structured term schema: named insured, mailing/risk
   addresses, policy period (effective/expiration), coverage parts
   (property, liability, auto, inland marine, …), limits per part, deductibles,
   forms & endorsements (ISO/AAIS numbers), additional insureds, premiums.
3. Diff underwriting-intent vs issued-policy with a closed taxonomy.
4. Emit discrepancy report JSON: `PASS | FLAG` + list of
   `{type, severity, field, underwriting_value, policy_value, citation,
   correction}`. Human (underwriter or QC) signs off.

## Benchmark contracts

See `CONTRACTS.md` — fixed discrepancy taxonomy + severity weights, scoring
functions, contamination scheme, benchmark rules. Changes require a
DECISIONS.md entry with evidence.

## Directory layout

```
forge/      seeded binder/policy generator + diff verifier-as-oracle +
            contamination monitor + golden benchmark (pkg suture_forge)
model/      multimodal dataset builder, QLoRA SFT, GRPO RLVR, benchmark eval,
            frontier head-to-head (pkg suture_model)
cloud/      Modal app + Dockerfile + checkpoint sync + GCP spot scripts
eval/       deterministic golden harness
docs/       corpus (ISO/AAIS/ACORD reference), DECISIONS.md, BENCHMARK.md,
            HANDOFF.md, methodology.md
```

## Training stack & cloud

Identical to the shared stack (`docs/methodology.md`): QLoRA 4-bit SFT on
verifier-filtered distilled traces → GRPO/Dr.GRPO (DAPO-style) RLVR against
the diff oracle → ReST-EM self-play → s1-style curation → benchmark.
Modal `your-modal-profile` (primary, $30/mo), GCP `your-gcp-project`
(fallback $300). Smoke LoRA before real runs (DeltaNet tooling gate).

## Targets (golden benchmark, held-out seed, zero contamination)

| Metric | Target |
|---|---|
| Severity-weighted discrepancy recall | **> 0.95** |
| Injected-error recall (all classes) | **> 95%** |
| Precision (no hallucinated diffs) | **> 95%** |
| HIGH-severity recall (coverage gap / missing endorsement) | **100%** |
| Citation / field exact-match | **> 95%** |
| Parse rate | 100% |

Head-to-head vs Qwen3.8-2.4T-A95B, DeepSeek v4-flash, base Qwen3.8-27B.

## Phases

- **P0** scaffold + CONTRACTS (current state)
- **P1** term ontology + diff oracle engine + hand-verified cases
- **P2** binder/policy generator (inject N discrepancies, oracle gate) +
      golden benchmark
- **P3** multimodal dataset builder + QLoRA SFT on Modal
- **P4** GRPO RLVR
- **P5** self-play + judge calibration
- **P6** head-to-head benchmark + model card + writeup

## Risks (honest)

- **Synthetic-only fidelity** — policies are the most templated documents in
  existence; carrier data optional later.
- **Format heterogeneity / OCR** of declarations pages — augment.
- **Legal/regulatory** — position as an internal audit tool; human sign-off.