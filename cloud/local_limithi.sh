#!/usr/bin/env bash
# LIMIT_HIGHER-only gold mix. Replays train_numeric so LOWER/DED do not drop.
# Same render as sft-numeric. Never trains on seed 777.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
N="${LIMITHI_N:-1200}"

cd "$ROOT/forge"
PYTHONPATH=src uv run python -m suture_forge.cli pilot --seed 17 --n "$N" \
  --boost-types LIMIT_HIGHER --boost-frac 0.85 --out data/pool-17.jsonl

cd "$ROOT/model"
PYTHONPATH=src:../forge/src uv run python -m suture_model.distill \
  --tasks-file ../forge/data/pool-17.jsonl \
  --blocked ../forge/data/train.jsonl \
  --blocked ../forge/data/val.jsonl \
  --blocked ../forge/data/benchmark.jsonl \
  --gold-train ../forge/data/train_numeric.jsonl \
  --filter-only --out ../forge/data/train_limithi.jsonl

cd "$ROOT/forge"
PYTHONPATH=src uv run python -m suture_forge.cli leakprobe --train data/train_limithi.jsonl --eval-file data/val.jsonl
PYTHONPATH=src uv run python -m suture_forge.cli leakprobe --train data/train_limithi.jsonl --eval-file data/benchmark.jsonl

cd "$ROOT/model"
PYTHONPATH=src:../forge/src uv run python -m suture_model.train \
  --data ../forge/data/train_limithi.jsonl --dry-build --out /tmp/suture-limithi-dry
