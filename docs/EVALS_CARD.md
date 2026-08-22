---
license: apache-2.0
pretty_name: Suture evals
tags:
  - insurance
  - document-qc
  - evaluation
configs:
  - config_name: sft-dedhi
    data_files: data/sft-dedhi.jsonl
  - config_name: sft-limithi
    data_files: data/sft-limithi.jsonl
  - config_name: sft-ded
    data_files: data/sft-ded.jsonl
  - config_name: luna
    data_files: data/luna.jsonl
  - config_name: qwen3vl-8b-base
    data_files: data/qwen3vl-8b-base.jsonl
---

# Suture evals

Published predictions on the seed-777 gold in [`caiotheodoro/suture`](https://huggingface.co/datasets/caiotheodoro/suture) (`benchmark`). Score locally with no GPU:

```sh
cd forge && PYTHONPATH=src uv run python -m suture_forge.cli class-report \
  --gold benchmark.jsonl --pred sft-dedhi.jsonl
```

| Config | System | 777 recall | HIGH | Prec | Parse |
|---|---|---:|---:|---:|---:|
| `sft-dedhi` | published adapter | **0.959** | **0.969** | **0.956** | **1.0** |
| `sft-limithi` | prior published | 0.839 | 0.893 | 0.870 | 1.0 |
| `sft-ded` | unpublished DED mix | 0.886 | 0.913 | 0.941 | 1.0 |
| `luna` | GPT-5.6 Luna zero-shot | 0.373 | 0.388 | 0.344 | 0.972 |
| `qwen3vl-8b-base` | base, no adapter | 0.098 | 0.115 | 0.278 | 0.973 |

Each row: `task_id`, `predicted`, `raw`, `score`. Gold is in the other dataset — do not train on these files.

Paper: [caiotheodoro/suture](https://github.com/caiotheodoro/suture). Adapter: [`caiotheodoro/suture-8b`](https://huggingface.co/caiotheodoro/suture-8b).
