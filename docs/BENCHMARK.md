# Suture — Benchmark Report

Seed-777 n=1000, 739 FLAG, train overlap 0. Same two PNGs, same scorer.
Suture model is 8B QLoRA ReST-EM, not 27B+RLVR. DeepSeek v4-flash is text-only (not scored).
Citation EM on SFT rows is gold-string cloning, not the money metric.

| Model | Severity-w. recall | HIGH recall | Precision | Parse | Citation |
|---|---|---|---|---|---|
| **ReST-EM `/checkpoints/sft-restem/final`** | **0.622** | **0.756** | **0.691** | **1.0** | 0.998 |
| distill `/checkpoints/sft-distill/final` | 0.604 | 0.733 | 0.665 | 1.0 | 1.000 |
| GPT-5.6 Luna (zero-shot, vision) | 0.373 | 0.388 | 0.344 | 0.972 | 0.000 |
| SFT `/checkpoints/sft-vl/final` | 0.163 | 0.171 | 0.244 | 0.924 | 0.404 |
| 8B base (zero-shot) | 0.098 | 0.115 | 0.278 | 0.973 | 0.000 |
| Qwen3.8-2.4T-A95B | — | — | — | — | not run |
| DeepSeek v4-flash | — | — | — | — | text-only API |

ReST-EM: ap-UmZDzWw3MfKVr7FYpRgYZ3 `/checkpoints/eval/sft-restem-bench777.jsonl`.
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
| **ReST-EM `/checkpoints/sft-restem/final`** | **0.820** | **0.862** | **0.785** | **1.0** | 1.0 |
| distill `/checkpoints/sft-distill/final` | 0.799 | 0.862 | 0.658 | 1.0 | 1.0 |
| GRPO `/checkpoints/rlvr-g8` | 0.770 | 0.862 | 0.687 | 1.0 | 1.0 |
| SFT `/checkpoints/sft-vl/final` | 0.216 | 0.241 | 0.236 | 0.938 | 0.462 |
| 8B base (no adapter) | 0.038 | 0.034 | 0.095 | 0.988 | 0.000 |
| GRPO `/checkpoints/rlvr-50` | 0.135 | 0.103 | 0.147 | 0.963 | 0.300 |
| GRPO `/checkpoints/rlvr-50b` | 0.069 | 0.069 | 0.174 | 0.988 | 0.250 |

Runs: restem AWS val JSONL; distill ap-GIwgKUAjCz4aRPfgOjzh1L;
rlvr-g8 ap-vskpOPuUdreZ1pmo8AnZKL; SFT ap-DL3Cgan9qPOUwFfVdAictx;
base ap-Kh7kMPmNYGZ0GP9Nyvm6FI; rlvr-50 ap-jGpEfd61MnJpMArgsdeJM5;
rlvr-50b ap-ZGD41QvidqfeYVrDT1mRK1.

## Seed-777 per-class (restem vs distill)

Same JSONL, `class-report`. Money metric is type recall, not citation.

| Class | Distill rec | Restem rec | Restem prec |
|---|---:|---:|---:|
| NAMED_INSURED | 1.00 | 1.00 | 1.00 |
| AI_ADDED | 0.99 | 0.99 | 0.85 |
| PERIOD_MISMATCH | 0.80 | 0.85 | 0.97 |
| PREMIUM_MISMATCH | 0.81 | 0.82 | 0.86 |
| COVERAGE_MISSING | 0.79 | 0.77 | 0.78 |
| FORM_ADDED | 0.70 | 0.75 | 0.76 |
| FORM_MISSING | 0.55 | 0.61 | 0.66 |
| COVERAGE_ADDED | 0.49 | 0.49 | 0.40 |
| AI_MISSING | 0.44 | 0.46 | 0.72 |
| DEDUCTIBLE_LOWER | 0.21 | 0.22 | 0.68 |
| LIMIT_HIGHER | 0.15 | 0.20 | 0.24 |
| LIMIT_LOWER | 0.13 | 0.14 | 0.41 |
| DEDUCTIBLE_HIGHER | 0.10 | 0.07 | 0.16 |

