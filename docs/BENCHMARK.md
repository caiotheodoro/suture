# Suture — Benchmark Report

Seed-777 n=1000, 739 FLAG, train overlap 0. Same two PNGs, same scorer.
Suture model is 8B SFT, not 27B+RLVR. DeepSeek v4-flash is text-only (not scored).

| Model | Severity-w. recall | HIGH recall | Precision | Parse | Citation |
|---|---|---|---|---|---|
| GPT-5.6 Luna (zero-shot, vision) | **0.373** | **0.388** | **0.344** | 0.972 | 0.000 |
| **SFT `/checkpoints/sft-vl/final`** | 0.163 | 0.171 | 0.244 | 0.924 | **0.404** |
| 8B base (zero-shot) | 0.098 | 0.115 | 0.278 | 0.973 | 0.000 |
| Qwen3.8-2.4T-A95B | — | — | — | — | not run |
| DeepSeek v4-flash | — | — | — | — | text-only API |

Luna used CONTRACTS type ids (unlike specula's label run) but empty citations.
One Luna request timed out (unparsed). JSONL `forge/data/eval-luna.jsonl`.
SFT: ap-qbhWMNFe3CzjiMSGyykf3D `/checkpoints/eval/sft-vl-bench777.jsonl`.
8B base: ap-BKUHnlVNgv3MWSfc8U045y `/checkpoints/eval/8b-base-bench777.jsonl`.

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
