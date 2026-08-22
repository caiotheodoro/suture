#!/usr/bin/env bash
# Local numeric-loop data + dataset build. No GPU. Never trains on seed 777.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BOOST="LIMIT_LOWER,LIMIT_HIGHER,DEDUCTIBLE_HIGHER"
N="${NUMERIC_N:-1200}"

cd "$ROOT/forge"
PYTHONPATH=src uv run python -m suture_forge.cli pilot --seed 13 --n "$N" \
  --boost-types "$BOOST" --boost-frac 0.5 --out data/pool-13.jsonl

cd "$ROOT/model"
PYTHONPATH=src:../forge/src uv run python -m suture_model.distill \
  --tasks-file ../forge/data/pool-13.jsonl \
  --blocked ../forge/data/train.jsonl \
  --blocked ../forge/data/val.jsonl \
  --blocked ../forge/data/benchmark.jsonl \
  --gold-train ../forge/data/train.jsonl \
  --filter-only --out ../forge/data/train_numeric.jsonl

cd "$ROOT/forge"
PYTHONPATH=src uv run python -m suture_forge.cli leakprobe --train data/train_numeric.jsonl --eval-file data/val.jsonl
PYTHONPATH=src uv run python -m suture_forge.cli leakprobe --train data/train_numeric.jsonl --eval-file data/benchmark.jsonl

cd "$ROOT/model"
PYTHONPATH=src:../forge/src uv run python -m suture_model.train \
  --data ../forge/data/train_numeric.jsonl --dry-build --out /tmp/suture-numeric-dry
