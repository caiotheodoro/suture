#!/usr/bin/env bash
# Contrastive DED mix. Equal LOWER/HIGHER boost — do not boost HIGHER alone
# (40/51 limithi HIGHER FPs were gold LOWER). Replays train_limithi.
# Never trains on seed 777. GPU SFT is Modal, not this script.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
N="${DED_N:-1200}"

cd "$ROOT/forge"
PYTHONPATH=src uv run python -m suture_forge.cli pilot --seed 19 --n "$N" \
    --boost-types DEDUCTIBLE_LOWER,DEDUCTIBLE_HIGHER --boost-frac 0.85 \
    --out data/pool-19.jsonl

cd "$ROOT/model"
PYTHONPATH=src:../forge/src uv run python -m suture_model.distill \
  --tasks-file ../forge/data/pool-19.jsonl \
  --blocked ../forge/data/train.jsonl \
  --blocked ../forge/data/val.jsonl \
  --blocked ../forge/data/benchmark.jsonl \
  --gold-train ../forge/data/train_limithi.jsonl \
  --filter-only --out ../forge/data/train_ded.jsonl

cd "$ROOT/forge"
PYTHONPATH=src uv run python -m suture_forge.cli leakprobe --train data/train_ded.jsonl --eval-file data/val.jsonl
PYTHONPATH=src uv run python -m suture_forge.cli leakprobe --train data/train_ded.jsonl --eval-file data/benchmark.jsonl

cd "$ROOT/model"
PYTHONPATH=src:../forge/src uv run python -m suture_model.train \
  --data ../forge/data/train_ded.jsonl --dry-build --out /tmp/suture-ded-dry
