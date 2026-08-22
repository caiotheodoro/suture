#!/usr/bin/env bash
# DEDUCTIBLE_HIGHER gold mix. Replays train_ded so LOWER 0.897 cannot collapse.
# Not an equal LOWER/HIGHER boost (that left the 34 HIGHER FNs untouched).
# Never trains on seed 777. GPU SFT is Modal, not this script.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
N="${DEDHI_N:-1200}"

cd "$ROOT/forge"
PYTHONPATH=src uv run python -m suture_forge.cli pilot --seed 23 --n "$N" \
    --boost-types DEDUCTIBLE_HIGHER --boost-frac 0.85 \
    --out data/pool-23.jsonl

cd "$ROOT/model"
PYTHONPATH=src:../forge/src uv run python -m suture_model.distill \
  --tasks-file ../forge/data/pool-23.jsonl \
  --blocked ../forge/data/train.jsonl \
  --blocked ../forge/data/val.jsonl \
  --blocked ../forge/data/benchmark.jsonl \
  --gold-train ../forge/data/train_ded.jsonl \
  --filter-only --out ../forge/data/train_dedhi.jsonl

cd "$ROOT/forge"
PYTHONPATH=src uv run python -m suture_forge.cli leakprobe --train data/train_dedhi.jsonl --eval-file data/val.jsonl
PYTHONPATH=src uv run python -m suture_forge.cli leakprobe --train data/train_dedhi.jsonl --eval-file data/benchmark.jsonl

cd "$ROOT/model"
PYTHONPATH=src:../forge/src uv run python -m suture_model.train \
  --data ../forge/data/train_dedhi.jsonl --dry-build --out /tmp/suture-dedhi-dry
