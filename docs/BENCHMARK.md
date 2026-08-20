# Suture — Benchmark Report

Seed-777 n=1000, 739 FLAG, train overlap 0. Suture model is 8B SFT
(`Qwen/Qwen3-VL-8B-Instruct` QLoRA), not 27B+RLVR. Frontier not run.

| Model | Severity-w. recall | HIGH recall | Precision | Parse | Citation |
|---|---|---|---|---|---|
| **SFT `/checkpoints/sft-vl/final`** | 0.163 | 0.171 | 0.244 | 0.924 | 0.404 |
| Qwen3.8-2.4T-A95B (frontier) | — | — | — | — | — |
| DeepSeek v4-flash (frontier) | — | — | — | — | — |
| 8B base (zero-shot) | val only: 0.038 | 0.034 | 0.095 | 0.988 | 0.000 |

Run: `modal run --detach cloud/modal_eval.py --data forge/data/benchmark.jsonl --adapter /checkpoints/sft-vl/final --name sft-vl-bench777`
ap-qbhWMNFe3CzjiMSGyykf3D exit 0, scored_now 1000, JSONL `/checkpoints/eval/sft-vl-bench777.jsonl`.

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
