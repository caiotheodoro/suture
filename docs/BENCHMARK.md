# Suture — Benchmark Report

_Template. Populated after P6 (head-to-head vs frontier)._

| Model | Severity-w. recall | HIGH recall | Precision | Parse |
|---|---|---|---|---|
| **Suture (Qwen3.8-27B QLoRA + RLVR)** | — | — | — | — |
| Qwen3.8-2.4T-A95B (frontier) | — | — | — | — |
| DeepSeek v4-flash (frontier) | — | — | — | — |
| Base Qwen3.8-27B (zero-shot) | — | — | — | — |

Run book: `cd forge && uv run python -m suture_forge.cli pilot --seed 777 --n 1000 --out data/benchmark.jsonl` then `model` bench eval. Contamination: train/bench signature overlap = 0; leak probe ROC green.

## Val n=80 (seed-7 holdout, 2026-08-19)

Not the seed-777 benchmark. Same scorer. Adapter is Qwen3-VL-8B QLoRA.

| Model | Severity-w. recall | HIGH recall | Precision | Parse | Citation |
|---|---|---|---|---|---|
| **SFT `/checkpoints/sft-vl/final`** | 0.216 | 0.241 | 0.236 | 0.938 | 0.462 |
| 8B base (no adapter) | 0.038 | 0.034 | 0.095 | 0.988 | 0.000 |
| GRPO `/checkpoints/rlvr-50` | 0.135 | 0.103 | 0.147 | 0.963 | 0.300 |
| GRPO `/checkpoints/rlvr-50b` | 0.069 | 0.069 | 0.174 | 0.988 | 0.250 |

Runs: SFT ap-DL3Cgan9qPOUwFfVdAictx; base ap-Kh7kMPmNYGZ0GP9Nyvm6FI;
rlvr-50 ap-jGpEfd61MnJpMArgsdeJM5; rlvr-50b ap-ZGD41QvidqfeYVrDT1mRK1.
