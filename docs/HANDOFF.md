# Suture — Handoff (fresh-agent bootstrap)

**What this is:** a fine-tune of Qwen3.8-27B (28B multimodal, Apache-2.0) that
diffs an underwriting binder vs the issued policy → structured discrepancy
report (policy-issuance QC). Specs: `README.md` (atomic spec),
`CONTRACTS.md` (fixed benchmark contracts), `docs/methodology.md` (shared
recipe across specula, suture, plumb, habeas).

## Repo map

```
forge/    suture_forge: seeded binder/policy generator + diff verifier-as-
          oracle + contamination monitor + CLI (pilot/split/leakprobe/benchmark)
model/    suture_model: dataset builder, train entry, benchmark eval,
          schema.py = model-output contract + parser + SYSTEM_PROMPT
cloud/    Modal app (L4 24GB, QLoRA) + Dockerfile + GCP spot script
eval/     deterministic golden harness notes
docs/     DECISIONS.md, BENCHMARK.md (report template), HANDOFF.md,
          methodology.md
```

## Status (2026-08-19)

- **P0 scaffold**: complete.
- **P1 forge**: complete — ISO catalog in `docs/corpus/iso-aais-acord.md`,
  mailing/risk address copied (not a 14th class), difficulty drives decoys/
  near-miss/OCR, scorer has precision + HIGH recall + citation exact-match
  (unparseable FLAG tasks keep recall weight), `benchmark` CLI, split on
  difficulty decile. `make validate` 23 green.
- **P1 model**: complete — dataset_builder (two images, sha256 self-check,
  `--rlvr-out` rejects SFT), benchmark_eval (mock + JSONL resume), train
  entry with empty-data fail-loud, SYSTEM_PROMPT lists CONTRACTS ids.
  `cd model && uv run pytest -q` 32 green (no torch).
- **P2+ not started**: seed-777 golden benchmark regen, cloud/modal_train
  real dataset path, smoke LoRA, RLVR, head-to-head.

## Next actions

1. **P2**: regen seed-7 train/val (signatures changed with ontology), then
   `cli benchmark --seed 777 --n 1000`; leakprobe vs train.
2. **cloud-train**: wire `modal_train.py` to `suture_model.train` (it currently
   trains on an empty dataset). `enable_thinking=False`.
3. **P3**: `modal run cloud/modal_train.py --smoke` then schema-lock SFT.
   Do not mix RLVR into SFT. Do not continue from a collapsed GRPO run.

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
