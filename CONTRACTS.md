# Policyforge — Benchmark & Scoring Contracts (FIXED)

The fixed contracts of the Policyforge benchmark. Changes require a
DECISIONS.md entry with measured evidence. Generator, verifier, scorer,
contamination monitor, and eval harness all conform.

## 1. Task definition

One task = underwriting submission + issued policy, presented as images
(rendered ACORD-style binder + declarations page + forms schedule), plus
ground-truth structured fields for oracle tracing.

The model emits a discrepancy report JSON:

```json
{
  "verdict": "PASS" | "FLAG",
  "discrepancies": [
    {
      "type": "DISCREPANCY_TYPE",
      "severity": "HIGH" | "MEDIUM" | "LOW",
      "field": "COVERAGE.PROPERTY",
      "underwriting_value": "60,000",
      "policy_value": "50,000",
      "citation": "Declarations p.1 / Binder Line 14",
      "correction": "issue policy limit of 60,000"
    }
  ]
}
```

`PASS` ⟺ `discrepancies == []`. At most one discrepancy per (field, type).

## 2. Discrepancy taxonomy + severity weights

| Class | id | Severity | Weight |
|---|---|---|---|
| Coverage present in binder, missing in policy | `COVERAGE_MISSING` | HIGH | 1.0 |
| Endorsement/form present in binder, missing in policy | `FORM_MISSING` | HIGH | 1.0 |
| Additional insured in binder, missing in policy | `AI_MISSING` | HIGH | 1.0 |
| Policy period / effective date differs | `PERIOD_MISMATCH` | HIGH | 1.0 |
| Named insured differs | `NAMED_INSURED` | HIGH | 1.0 |
| Limit lower than agreed | `LIMIT_LOWER` | MEDIUM | 0.6 |
| Deductible higher than agreed | `DEDUCTIBLE_HIGHER` | MEDIUM | 0.6 |
| Premium differs from quote | `PREMIUM_MISMATCH` | MEDIUM | 0.6 |
| Coverage present in policy, absent from binder | `COVERAGE_ADDED` | LOW | 0.3 |
| Form/endorsement added in policy | `FORM_ADDED` | LOW | 0.3 |
| Additional insured added in policy | `AI_ADDED` | LOW | 0.3 |
| Limit higher than agreed | `LIMIT_HIGHER` | LOW | 0.3 |
| Deductible lower than agreed | `DEDUCTIBLE_LOWER` | LOW | 0.3 |

Severity-weighted recall `R_w = Σ w·caught / Σ w` over discrepancy-bearing
tasks; a discrepancy is **caught** iff the model emits an object whose `type`
matches (HIGH classes must also match severity). Precision = caught / emitted
(unmatched = false positive). Unparseable output = parse miss.

## 3. Oracle (verifier-as-oracle)

The oracle `policyforge_forge.verify` compares the structured binder terms vs
the structured policy terms and emits the exact discrepancy set. The
generator renders a consistent policy from the binder, then injects N
discrepancies into the policy fields; every task runs the self-check gate
(oracle must equal injected set; regenerate on mismatch). 100% agreement is
structural.

Term ontology (P1 completes against public ISO/AAIS/ACORD references):

- Parties: named insured, additional insureds, mailing/risk address
- Period: effective date, expiration date, term
- Coverages: property, general liability, auto, inland marine, crime,
  equipment breakdown, umbrella — each with limit + deductible
- Forms/endorsements: ISO/AAIS form numbers
- Premium: annual premium, installments

## 4. Data & splits

- **Train/val** stratified by (difficulty decile × discrepancy class), seed 7;
  disjoint on `task_id` and SHA-256 field-level signatures; build refuses on
  overlap > 0.
- **Benchmark**: ~1,000 held-out tasks, seed 777, zero signature overlap.
- **Difficulty** 0–1: number of decoys (benign rephrasings), OCR noise,
  near-miss values (limits within 5%, similar form numbers).

## 5. Contamination monitor

Task signature = SHA-256 over sorted (field, value) pairs of both documents'
ground-truth fields. Leak probe fires 1.0 on leaked sets, 0.0 on clean.

## 6. Benchmark rules

- Same system prompt for every model; non-thinking verdict output.
- Frontier models scored with identical inputs + scoring code.
- Unparseable output = parse miss, counted honestly.
- Concurrent eval with JSONL checkpointing.

## 7. Judge calibration (residual prose only)

Pairwise, position-swapped, temp 0, majority ≥3, bootstrap CIs, kappa ≥ 0.85
vs golden-100. Never for core verdicts.