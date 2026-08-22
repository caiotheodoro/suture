# Suture training process

What we trained, in order, on which mix, what the gate said, and what we did next. Dated entries live in `DECISIONS.md`. How to run the next job lives in `HANDOFF.md`. The public number lives in `README.md`.

**Stack.** Base `Qwen/Qwen3-VL-8B-Instruct`. Modal L4, 4-bit QLoRA, r=32 α=64, 384px thumbs, thinking off. Train/val seed 7 (320 / 80). Contracted eval seed 777, n=1000, 739 FLAG, train overlap 0. Oracle is `suture_forge.verify`.

**Rules that never moved.** No 777 in train. Leakprobe 0 vs val and vs 777. Publish only when every written 777 gate holds. 27B stays opt-in. `modal run --detach`. Do not overwrite a published path on val alone.

## Stack lock (2026-08-19)

Primary GPU is Modal L4. Smoke and full SFT stay 4-bit. Default backbone is 8B Instruct, not 27B. Two images, 384px, NLL. Specula already showed thinking tokens and 27B RLVR recall 0.000 on this SKU.

## sft-vl (2026-08-19 to 2026-08-20)

First 2-epoch SFT on seed-7 `train.jsonl` n=320. Token accuracy plateaued at 0.51. `max_length` 2048 did not add tokens. Typed two-image rows saved `/checkpoints/sft-vl/final` (ap-jUM626Iji7P9EqHCG0JYu7).

Val n=80: parse 0.9375, recall 0.216, HIGH 0.241, prec 0.236 (ap-DL3Cgan9qPOUwFfVdAictx). Token accuracy was the wrong gate. Parse was enough to try GRPO. Content was not a QC win.

Seed-777: recall 0.163, HIGH 0.171, prec 0.244, parse 0.924 (ap-qbhWMNFe3CzjiMSGyykf3D). Val lied high. 777 is the number.

## GRPO (2026-08-19 to 2026-08-20)

50-step G=2 from sft-vl (`rlvr-50`). Parse 0.9375 → 0.9625. Recall 0.216 → 0.135. First completion was empty PASS. Old reward made constant PASS cheaper than listing.

Retried with zero-recall FLAG at -1.0 (`rlvr-50b`). Mean length 22, last step length 13. Val recall 0.216 → 0.069, parse 0.9875. G=2 keeps the short parseable PASS.

Later G=8 from distill (`rlvr-g8`, ap-cvshcFM3Ur7nMokuYkoBR5): no OOM, no G=2 collapse, val recall 0.799 → 0.770. Do not publish GRPO. Keep SFT.

## Luna H2H (2026-08-20)

Same 777 gold, same scorer.

- Luna: recall 0.373, HIGH 0.388, prec 0.344, parse 0.972
- sft-vl: 0.163 / 0.171 / 0.244 / 0.924
- 8B base: 0.098 / 0.115 / 0.278 / 0.973 (ap-BKUHnlVNgv3MWSfc8U045y)

Luna lists types. SFT lists citations (0.404 vs 0). DeepSeek vision was text-only, unscored. OpenAI credits died before Luna traces. Gold JSON became the teacher.

## distill, seed 11 (2026-08-20)

`train_mix.jsonl` n=1520 = seed-7 320 + seed-11 gold 1200. leakprobe 0. Continue sft-vl → `/checkpoints/sft-distill/final` (ap-WLP6HI5H7l9WqLdQnUaJLI, 760 steps, 384px). Native-640 cancelled at 290/760.

Val: recall 0.799, HIGH 0.862, prec 0.658, parse 1.0.
777: recall 0.604, HIGH 0.733, prec 0.665, parse 1.0 (ap-WGkWnIl7FbemhBW0ZdnXf4). Beats Luna on types. Weak: DEDUCTIBLE_HIGHER 0.10, LIMIT_LOWER 0.13, LIMIT_HIGHER 0.15.

## ReST-EM (2026-08-20 to 2026-08-21)

G=8 GRPO did not lift val, so ReST-EM ran from distill, not from GRPO. Pool = train ∪ mix difficulty top 10% (446 prompts), gold kept as a candidate. EC2 `g6.xlarge` 1× L4 (`<instance-id>`). Continue → `/checkpoints/sft-restem/final`.

Val: 0.820 / 0.862 / 0.785 vs distill 0.799.
777: 0.622 / 0.756 / 0.691 / 1.0 (ap-UmZDzWw3MfKVr7FYpRgYZ3). First publish. Distill stays on the volume.

Class report on that 777: DEDUCTIBLE_HIGHER 0.07, LIMIT_* ≤ 0.20. Listing of gold types moved. Reading of numbers did not. Recall-lift loop closed. Next loop is numeric classes.

## Numeric + split-line (2026-08-21)

Forge put `limit` and `deductible` on separate larger lines. Mix `train_numeric.jsonl` seed 13, boost 0.5 on LIMIT_* / DEDUCTIBLE_HIGHER, plus seed-7 replay, n=1520, leakprobe 0. Continue restem → `/checkpoints/sft-numeric/final` (ap-MmQpgNsbxWa81sQT3Ml2Ry, 380 steps).

777: 0.788 / 0.854 / 0.805 / 1.0. LIMIT_LOWER 0.740, DEDUCTIBLE_HIGHER 0.522, LIMIT_HIGHER **0.309** (bar 0.35). Do not publish. Restem-on-new-render 777 is 0.634, so the PNG change did not tank the prior adapter.

Seed-17 LIMIT_HIGHER mix n=2720, leakprobe 0. Continue numeric → `/checkpoints/sft-limithi/final`.

Val: 0.915 / 0.897 / 0.923.
777: **0.839 / 0.893 / 0.870 / 1.0**. LIMIT_LOWER 0.753, LIMIT_HIGHER 0.716, DEDUCTIBLE_HIGHER 0.507. All written gates held. Eval default → limithi. Hub `caiotheodoro/suture-8b` is this adapter (later overwritten).

## DED (2026-08-21 to 2026-08-22)

limithi `numeric-slice`: 40/51 DEDUCTIBLE_HIGHER FPs are gold DEDUCTIBLE_LOWER. Sign, not unread digits (DED is always ×2).

Seed-19 equal LOWER/HIGHER boost 0.85, replay limithi, n=3920, leakprobe 0. Continue limithi → `/checkpoints/sft-ded/final` (ap-5n4OCpsVn5yKxj1hOautQd, 980 steps).

Val: 0.922 / 0.897 / 0.952. Val DED_HIGHER gold n=0.
777: 0.886 / 0.913 / 0.941 / 1.0. DED_LOWER 0.494 → 0.897. HIGHER prec 0.407 → 0.700. HIGHER rec **0.507** (34 FN, same as limithi). Do not publish. Swap FPs 40 → 6.

## dedhi (2026-08-22)

#13: seed 23, boost DEDUCTIBLE_HIGHER 0.85, replay `train_ded.jsonl` → `train_dedhi.jsonl` n=5120, leakprobe 0. Continue sft-ded → `/checkpoints/sft-dedhi/final` (ap-jcKxWhOr4Z1gXRMdIiQUA2, 1280 steps). G=8 ReST-EM on the 34 held-out FNs is forbidden; gold fallback cannot beat gold on type recall.

Val: 1.000 / 1.000 / 0.970. DED_HIGHER gold n=0 again.
777: **0.959 / 0.969 / 0.956 / 1.0** (ap-XT2Il2eu1Dn06iplQwmRCz). DED_HIGHER 0.507 → 0.957 (FN 34 → 3). DED_LOWER 0.989. HIGHER prec 0.846. Twelve HIGHER FPs are OTHER/PASS, zero gold LOWER.

Eval default and Hub → sft-dedhi. limithi and sft-ded stay on the volume. CONTRACTS 0.95 rec and 0.95 prec hold. HIGH 0.969, not 1.00.

## What is on Hub now

- Adapter: [`caiotheodoro/suture-8b`](https://huggingface.co/caiotheodoro/suture-8b) = `/checkpoints/sft-dedhi/final`
- Gold: [`caiotheodoro/suture`](https://huggingface.co/datasets/caiotheodoro/suture)
- 777 preds: [`caiotheodoro/suture-evals`](https://huggingface.co/datasets/caiotheodoro/suture-evals)
- Collection: [`suture`](https://huggingface.co/collections/caiotheodoro/suture)

JSONL is Hub-only. gitignore stays.

## Stop

[#12](https://github.com/caiotheodoro/suture/issues/12): slice `AI_MISSING` 0.912 and `FORM_MISSING` 0.944 on the published 777 JSONL before any HIGH mix. Do not train 777.
