# Suture — Handoff (fresh-agent bootstrap)

**What this is:** a fine-tune of Qwen3.8-27B (28B multimodal, Apache-2.0) that
diffs an underwriting binder vs the issued policy → structured discrepancy
report (policy-issuance QC). Specs: `README.md` (atomic spec),
`CONTRACTS.md` (fixed benchmark contracts), `docs/methodology.md` (shared
recipe across specula, suture, plumb, habeas).

## Repo map

```
forge/    suture_forge: seeded binder/policy generator + diff verifier-as-
          oracle + contamination monitor + CLI (pilot/split/leakprobe)
model/    suture_model: dataset builder (stub), benchmark eval (stub),
          schema.py = model-output contract + parser + SYSTEM_PROMPT
cloud/    Modal app (L4 24GB, QLoRA) + Dockerfile + GCP spot script
eval/     deterministic golden harness notes
docs/     DECISIONS.md, BENCHMARK.md (report template), HANDOFF.md,
          methodology.md
```

## Status (2026-08-17)

- **P0 scaffold**: complete — README, CONTRACTS, forge (schema, diff oracle,
  generator, score, contamination, cli), model, cloud, docs.
- **Verified green**: `make validate` (5 tests; every discrepancy type
  reachable); 400-task pilot (301 FLAG), split overlap 0, contamination
  leak-probe ROC clean.
- **P1+ not started**: ontology verification, golden benchmark, dataset
  builder, SFT, RLVR, head-to-head.

## Next actions

1. **P1**: re-verify coverage/form ontology (ISO/AAIS/ACORD references) that
   the diff oracle relies on; add decoy rephrasings + OCR-noise augmentation.
2. **P2**: build golden benchmark (seed 777) via the CLI; run pilot/split/
   leakprobe on the full set.
3. **P3**: dataset builder + **smoke LoRA on Modal** to validate Qwen3.8-27B
   DeltaNet fine-tuning tooling (shared gate; specula is the lead).
4. Wire a provider adapter into `benchmark_eval._predict_one` for head-to-head.

## Bootstrap (fresh agent)

```sh
cd ~/Documents/personal/suture
make sync && make validate
cd forge && uv run python -m suture_forge.cli pilot --seed 7 --n 400 --out data/pilot.jsonl
cd forge && uv run python -m suture_forge.cli split --pilot data/pilot.jsonl --out-train data/train.jsonl --out-val data/val.jsonl
cd forge && uv run python -m suture_forge.cli leakprobe --train data/train.jsonl --eval-file data/val.jsonl
```

## Environment (already configured)

- **Modal**: profile `your-modal-profile` (token verified 2026-08-17, $30/mo free
  credit, L4 24GB). Volume `suture-checkpoints`.
- **gcloud**: active account `you@example.com`, project
  `your-gcp-project`, Compute API enabled, GPU quota 1000 (spot L4
  fallback).
- uv + Python ≥3.11; macOS: `make sync` runs `chflags -R nohidden .venv`.

## Parallel repos

specula (food-label compliance — lead), plumb (AIA pay-app review), habeas
(I-9 validation). Same scaffold/methodology; independently operable.
