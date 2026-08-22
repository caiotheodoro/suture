# Suture — Benchmark Report

Seed-777 n=1000, 739 FLAG, train overlap 0. Same scorer. Eval re-renders
from structured fields; split-line limit/deductible layout is current.
Rows below `sft-dedhi` that say *old pixels* used the one-line
`limit X / ded Y` PNG. DeepSeek v4-flash is text-only (not scored).
Citation EM on SFT rows is gold-string cloning, not the money metric.

| Model | Severity-w. recall | HIGH recall | Precision | Parse | Citation |
|---|---|---|---|---|---|
| **`/checkpoints/sft-dedhi/final` (published)** | **0.959** | **0.969** | **0.956** | **1.0** | 0.997 |
| sft-limithi (prior published) | 0.839 | 0.893 | 0.870 | 1.0 | 0.999 |
| sft-ded (unpublished; DED_HIGHER rec 0.507 missed 0.70) | 0.886 | 0.913 | 0.941 | 1.0 | 1.000 |
| sft-numeric (unpublished) | 0.788 | 0.854 | 0.805 | 1.0 | 0.997 |
| restem on split-line render | 0.634 | 0.795 | 0.704 | 1.0 | 1.000 |
| ReST-EM restem *old pixels* | 0.622 | 0.756 | 0.691 | 1.0 | 0.998 |
| distill `/checkpoints/sft-distill/final` *old pixels* | 0.604 | 0.733 | 0.665 | 1.0 | 1.000 |
| GPT-5.6 Luna (zero-shot, vision) | 0.373 | 0.388 | 0.344 | 0.972 | 0.000 |
| SFT `/checkpoints/sft-vl/final` | 0.163 | 0.171 | 0.244 | 0.924 | 0.404 |
| 8B base (zero-shot) | 0.098 | 0.115 | 0.278 | 0.973 | 0.000 |
| Qwen3.8-2.4T-A95B | — | — | — | — | not run |
| DeepSeek v4-flash | — | — | — | — | text-only API |

dedhi: `/checkpoints/eval/sft-dedhi-bench777.jsonl`
(`ap-XT2Il2eu1Dn06iplQwmRCz`).
sft-ded: `/checkpoints/eval/sft-ded-bench777.jsonl`
(`ap-lVJFgSbDMzfPKy88n6XAJ0`). Not published.
limithi: `/checkpoints/eval/sft-limithi-bench777.jsonl` (resume
ap-1S29Vr1cMQ4pRYsEn80kz1; first pass died at 183/1000).
numeric: `/checkpoints/eval/sft-numeric-bench777.jsonl`.
restem split-line: `/checkpoints/eval/sft-restem-bench777-newrender.jsonl`.
ReST-EM old pixels: ap-UmZDzWw3MfKVr7FYpRgYZ3 `/checkpoints/eval/sft-restem-bench777.jsonl`.
Distill: ap-WGkWnIl7FbemhBW0ZdnXf4 `/checkpoints/eval/sft-distill-bench777.jsonl`.
Luna used CONTRACTS type ids (unlike specula's label run) but empty citations.
One Luna request timed out (unparsed). JSONL `forge/data/eval-luna.jsonl`.
SFT: ap-qbhWMNFe3CzjiMSGyykf3D `/checkpoints/eval/sft-vl-bench777.jsonl`.
8B base: ap-BKUHnlVNgv3MWSfc8U045y `/checkpoints/eval/8b-base-bench777.jsonl`.

Run book: `cd forge && uv run python -m suture_forge.cli pilot --seed 777 --n 1000 --out data/benchmark.jsonl` then `model` bench eval. Contamination: train/bench signature overlap = 0; leak probe ROC green.

## Val n=80 (seed-7 holdout)

Not the seed-777 benchmark. Same scorer. Adapter is Qwen3-VL-8B QLoRA.

| Model | Severity-w. recall | HIGH recall | Precision | Parse | Citation |
|---|---|---|---|---|---|
| **`sft-dedhi` (published)** | **1.000** | **1.000** | **0.970** | **1.0** | 1.0 |
| sft-ded (unpublished) | 0.922 | 0.897 | 0.952 | 1.0 | 1.0 |
| `sft-limithi` (split-line, prior) | 0.915 | 0.897 | 0.923 | 1.0 | 1.0 |
| sft-numeric (split-line) | 0.844 | 0.793 | 0.848 | 1.0 | 1.0 |
| restem (split-line) | 0.775 | 0.828 | 0.746 | 1.0 | 1.0 |
| ReST-EM restem *old pixels* | 0.820 | 0.862 | 0.785 | 1.0 | 1.0 |
| distill `/checkpoints/sft-distill/final` *old pixels* | 0.799 | 0.862 | 0.658 | 1.0 | 1.0 |
| GRPO `/checkpoints/rlvr-g8` | 0.770 | 0.862 | 0.687 | 1.0 | 1.0 |
| SFT `/checkpoints/sft-vl/final` | 0.216 | 0.241 | 0.236 | 0.938 | 0.462 |
| 8B base (no adapter) | 0.038 | 0.034 | 0.095 | 0.988 | 0.000 |
| GRPO `/checkpoints/rlvr-50` | 0.135 | 0.103 | 0.147 | 0.963 | 0.300 |
| GRPO `/checkpoints/rlvr-50b` | 0.069 | 0.069 | 0.174 | 0.988 | 0.250 |

Runs: restem AWS val JSONL; distill ap-GIwgKUAjCz4aRPfgOjzh1L;
rlvr-g8 ap-vskpOPuUdreZ1pmo8AnZKL; SFT ap-DL3Cgan9qPOUwFfVdAictx;
base ap-Kh7kMPmNYGZ0GP9Nyvm6FI; rlvr-50 ap-jGpEfd61MnJpMArgsdeJM5;
rlvr-50b ap-ZGD41QvidqfeYVrDT1mRK1.

## Seed-777 per-class (dedhi published vs limithi)

Same gold `benchmark.jsonl`. Money metric is type recall, not citation.

| Class | Dedhi rec | Dedhi prec | Limithi rec | Limithi prec |
|---|---:|---:|---:|---:|
| NAMED_INSURED | **1.000** | 1.000 | 1.000 | 1.000 |
| COVERAGE_MISSING | **1.000** | 1.000 | 0.923 | 0.984 |
| PREMIUM_MISMATCH | **0.988** | 0.977 | 0.965 | 0.911 |
| DEDUCTIBLE_LOWER | **0.989** | 0.905 | 0.494 | 0.956 |
| AI_ADDED | **0.986** | 1.000 | 0.986 | 0.958 |
| PERIOD_MISMATCH | **0.975** | 1.000 | 0.864 | 0.972 |
| COVERAGE_ADDED | **0.959** | 1.000 | 0.863 | 0.984 |
| DEDUCTIBLE_HIGHER | **0.957** | 0.846 | 0.507 | 0.407 |
| FORM_MISSING | **0.944** | 0.957 | 0.845 | 0.845 |
| LIMIT_LOWER | **0.909** | 0.909 | 0.753 | 0.921 |
| AI_MISSING | **0.912** | 1.000 | 0.807 | 0.979 |
| FORM_ADDED | **0.883** | 0.958 | 0.844 | 0.903 |
| LIMIT_HIGHER | **0.864** | 0.909 | 0.716 | 0.690 |

Old-pixel restem vs distill class table is in git history / prior HANDOFF.

