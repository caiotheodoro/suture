# Suture — Handoff (fresh-agent bootstrap)

**What this is:** a fine-tune of Qwen3-VL-8B-Instruct (Apache-2.0; 27B is
opt-in) that diffs an underwriting binder vs the issued policy → structured
discrepancy report (policy-issuance QC). Specs: `README.md` (atomic spec),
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
  difficulty decile. `make validate` 24 green.
- **P1 model**: complete — dataset_builder (two images, sha256 self-check,
  `--rlvr-out` rejects SFT), benchmark_eval (mock + JSONL resume), train
  entry with empty-data fail-loud, SYSTEM_PROMPT lists CONTRACTS ids.
  `cd model && uv run pytest -q` 24 green (no torch).
- **P2 data**: seed-7 pilot 400 (306 FLAG) → train 320 / val 80 overlap 0;
  seed-777 benchmark 1000 (739 FLAG) train overlap 0; leakprobe ROC clean
  vs val and vs benchmark. JSONL is gitignored; regenerate with the CLI.
- **P2 cloud**: `modal_train.py` delegates to `suture_model.train`, always
  4-bit on `gpu="L4"`. Empty-dataset path is gone.
- **P3 smoke**: done. Default backbone is `Qwen/Qwen3-VL-8B-Instruct`.
  `modal run cloud/modal_train.py --smoke` on L4 printed SMOKE OK
  (ap-ZgCz93ofVUzR7QxKLtC0BG, 4/4 steps, train_loss 18.61, exit 0).
  27B remains `FULL_BASE_MODEL` / `--model`.
- **P3 SFT / schema**: `/checkpoints/sft-vl/final` is the SFT prior. Val
  n=80 parse_rate 0.9375, severity-weighted recall 0.216 (ap-DL3Cgan9qPOUwFfVdAictx).
- **P4 GRPO smoke**: RLVR SMOKE OK ap-osUl0ghuleX0tqKPXfJF5X, frac_reward_zero_std=0.
- **P4 GRPO-50**: miss. `/checkpoints/rlvr-50` val recall 0.135
  (ap-jGpEfd61MnJpMArgsdeJM5). `/checkpoints/rlvr-50b` (zero-recall floor)
  val recall 0.069, parse_rate 0.9875 (ap-ZGD41QvidqfeYVrDT1mRK1). Keep
  `/checkpoints/sft-vl/final`. `cd model && uv run pytest -q` 59 green.

- **P6 val (n=80)**: 8B base recall 0.038 / parse 0.9875
  (ap-Kh7kMPmNYGZ0GP9Nyvm6FI). SFT recall 0.216 / parse 0.9375.
- **P6 seed-777 (n=1000)**: Luna recall **0.373** / parse 0.972 / citation 0.
  SFT recall 0.163 / parse 0.924 / citation **0.404**. 8B base recall 0.098
  / parse 0.973 / citation 0. SFT beats base; Luna beats SFT on recall.
  DeepSeek not scored (text-only).

## Next actions

1. **Qwen 2.4T** if a vision host appears. Do not OCR-then-DeepSeek.
2. **GRPO later** only with G≥8 on a bigger GPU. L4 G=2 is closed.

## Bootstrap (fresh agent)

```sh
cd ~/Documents/personal/suture
make sync && make validate
cd forge && PYTHONPATH=src uv run python -m suture_forge.cli pilot --seed 7 --n 400 --out data/pilot.jsonl
cd forge && PYTHONPATH=src uv run python -m suture_forge.cli split --pilot data/pilot.jsonl --out-train data/train.jsonl --out-val data/val.jsonl
cd forge && PYTHONPATH=src uv run python -m suture_forge.cli leakprobe --train data/train.jsonl --eval-file data/val.jsonl
cd forge && PYTHONPATH=src uv run python -m suture_forge.cli leakprobe --train data/train.jsonl --eval-file data/benchmark.jsonl
cd forge && PYTHONPATH=src uv run python -m suture_forge.cli benchmark --seed 777 --n 1000 --out data/benchmark.jsonl --train data/train.jsonl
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
