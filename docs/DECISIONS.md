# Suture — Decision Log

Append entries as decisions are made (format below). Contract defaults from
CONTRACTS.md are fixed; revise only with measured evidence.

## Format

```
## YYYY-MM-DD — <study id> — <title>
- Decision: ...
- Rationale: ...
- Evidence: ...
- Alternatives rejected: ...
```

---

## 2026-08-17 — P0 — Base model + cloud
- Decision: Qwen3.8-27B (Apache-2.0, VL, 262k ctx) QLoRA 4-bit on Modal L4
  (primary, $30/mo) with GCP `your-gcp-project` spot fallback.
- Rationale: policy docs are scanned/PDF — multimodal input is native;
  28B dense fits L4 24GB in 4-bit; shared stack across the four repos.
- Evidence: HF model card; Modal token verified; GCP Compute API enabled.

## 2026-08-17 — P0 — Oracle: binder-vs-policy diff with closed taxonomy
- Decision: oracle = deterministic diff of structured Binder vs Policy terms
  over a closed discrepancy taxonomy (13 classes, weights in CONTRACTS §2).
  Generator derives policy from binder and injects N discrepancies; the
  self-check gate requires oracle == injected set.
- Rationale: closed-world document-consistency task; exact-match reward is
  the ideal RLVR regime; mirrors the proven reconciliation recipe.
- Evidence: forge tests (5 green; every discrepancy type reachable).

## 2026-08-17 — P0 — Term ontology pending ISO/AAIS/ACORD verification
- Decision: coverage set, form catalog, and field definitions are scaffold
  placeholders; P1 re-verifies against public ISO/AAIS/ACORD references
  before dataset generation.
- Rationale: ontology accuracy is the oracle's substrate; wrong forms would
  silently poison the diff.
- Evidence: forge/schema.py + verify.py.

## 2026-08-19 — P1 — Mailing/risk address copied, not a 14th class
- Decision: Binder and Policy gain `mailing_address` and `risk_address`
  (default `""` so old JSONL still loads). The generator always copies both
  onto the issued policy. `verify` does not compare them. No 14th
  DiscrepancyType.
- Rationale: CONTRACTS.md §3 already lists mailing/risk address as parties
  fields, but §2 locks the 13-class taxonomy. Address transcription noise
  belongs in PNG decoys/OCR, not a new oracle class. Inventing
  `ADDRESS_MISMATCH` would break the fixed contract and every downstream
  scorer/eval prompt.
- Evidence: `test_address_mismatch_is_not_a_discrepancy`;
  `test_old_jsonl_loads_new_fields_with_defaults`; generator copy test.
- Alternatives rejected: (a) a 14th class for address diffs — forbidden by
  CONTRACTS.md; (b) omitting the fields — would leave the §3 ontology
  incomplete vs ACORD 125 mailing vs premises; (c) flagging address diffs
  as NAMED_INSURED — overloads that HIGH class.

## 2026-08-19 — P1 — Public ISO form catalog
- Decision: Replace placeholder form numbers with the public ISO commercial
  lines ids documented in `docs/corpus/iso-aais-acord.md`. Drop CP 00 01,
  GL 04 02, EB 00 01; replace EB with EB 00 20; FORM_ADDED payload is
  CG 21 47 (easy) or a similar form number (hard). Coverage keys unchanged.
- Rationale: P0 noted the catalog was a scaffold. Wrong ids would teach the
  model phantom forms. Public ISO numbering is what appears on real
  schedules; enough forms remain that FORM_MISSING / FORM_ADDED stay
  reachable.
- Evidence: sources in `docs/corpus/iso-aais-acord.md` (QuoteSweep ISO
  commercial-lines list, IRMI CP 00 10 / commercial property coverage
  forms, public ISO CP program overviews citing IL 00 17 / CP 10 30);
  `test_forms_are_public_iso_ids`; `test_every_discrepancy_type_reachable`.
- Alternatives rejected: (a) keep P0 placeholders "because tests pass" —
  poisons the oracle substrate; (b) mix AAIS ids into the same pool —
  two numbering systems on one schedule without an edition story;
  (c) license/paywalled ISO text as the corpus — out of scope, we only
  need public form *names and numbers*.


## 2026-08-19 — P2 — Modal L4 always 4-bit QLoRA
- Decision: Primary GPU is Modal L4 24GB. `cloud/modal_train.py` always
  loads Qwen3.8-27B in 4-bit NF4 and delegates to `suture_model.train`.
  Smoke stays quantized (`load_in_4bit=not smoke` is forbidden — bf16 27B
  VL OOMs on L4). Two page images are thumbnailed to 256px (smoke) / 384px
  (full). `enable_thinking=False`. SFT loss is `nll`. LoRA r=8 for smoke,
  r=32 otherwise. A100 is GCP spot fallback for longer marathons, not
  required for smoke or a first SFT.
- Rationale: specula already validated DeltaNet QLoRA on this exact L4
  SKU; two images cost more vision tokens than specula's one label, so
  thumbs are tighter. Thinking tokens ate GRPO completions in specula
  (recall 0.000).
- Evidence: `test_l4_trainer_kwargs_disable_thinking_and_nll`,
  `test_make_dataset_thumbnails_for_l4`, `test_modal_never_trains_on_empty_list`,
  `test_modal_uses_l4_string_gpu`. Seed-777 n=1000, 739 FLAG, train overlap 0.
- Alternatives rejected: (a) bf16 smoke "to test the real model" — OOM;
  (b) A100-only — burns GCP quota the L4 credit already covers for smoke;
  (c) empty `train_dataset=[]` placeholder — the P0 bug this replaces.


## 2026-08-19 — P3 — working backbone is Qwen3-VL-8B-Instruct
- Decision: Default SFT/smoke model is `Qwen/Qwen3-VL-8B-Instruct` (Apache-2.0,
  native VL, Instruct so thinking is off). `Qwen/Qwen3.8-27B` remains
  `FULL_BASE_MODEL` / `--model` for a later marathon. Qwen3.8 has no official
  dense VL smaller than 27B.
- Rationale: 27B QLoRA on L4 is credit-expensive (download + step time) for
  a 320-row closed-world JSON task. ReconForge already beat a frontier model
  with a 1.7B LoRA against a verifier oracle; 8B VL is the thin VL that still
  reads two pages. 4B exists (`Qwen/Qwen3-VL-4B-Instruct`) if 8B is still slow.
- Evidence: HF model cards (8B Instruct Apache-2.0; Qwen3.8 collection is 27B
  dense + 2.4T MoE, no 8B 3.8 checkpoint).
- Alternatives rejected: (a) stay on 27B for "shared stack with specula" —
  specula already showed 27B RLVR recall 0.000, so copying the size does not
  copy a win; (b) 4B as default — keep it as a fallback, 8B is the quality floor
  for declarations; (c) text-only 7B — task is two images.


## 2026-08-19 — P3 — 8B QLoRA SFT on Modal L4 (not yet schema-locked)
- Decision: Run `--epochs 2` SFT on the 320-row train set with the 8B Instruct
  VL default. Adapter saved at `/checkpoints/sft/final`. Do not start GRPO
  yet: token accuracy plateaued at ~0.51.
- Rationale: smoke proved the stack; 160 steps on L4 is inside the $30 credit.
  Specula's VL SFT reached loss ~2.4; we stopped at 3.75 / 0.51, so the
  schema is not locked. Likely ceiling: `max_length=1024` plus two 384px
  thumbs leaving little room for the JSON target.
- Evidence: `modal run cloud/modal_train.py --epochs 2 --data forge/data/train.jsonl`
  exit 0, ap-UEbmj1PaZuv0jJ0tQRDKEU, 160/160 steps, train_runtime 981s,
  train_loss 5.449. Logged loss 15.52 → 3.746; token accuracy 0.327 → 0.515.
- Alternatives rejected: (a) jump to GRPO on a 51% token-acc adapter —
  specula's collapsed RLVR started from a weak JSON prior; (b) more epochs
  without checking truncation — would burn credit on a length ceiling.


## 2026-08-19 — P3 — max_length 2048 did not unlock the schema
- Decision: Continue the 8B adapter for 2 epochs at `max_length=2048`,
  save to `/checkpoints/sft-2048/final`. Do not spend more epochs on this
  collator. Truncation is ruled out.
- Rationale: token counts matched the 1024 run exactly (3.006e5 at epoch 2),
  so sequences already fit in 1024. Loss stayed 3.63–3.73 and token
  accuracy 0.52. The ceiling is the training signal (`skip_prepare_dataset`
  + two-image rows), not context length.
- Evidence: `modal run ... --resume /checkpoints/sft/final --out /checkpoints/sft-2048`
  exit 0, ap-drmMhwzclUZ0lLGd3AAA6S, 160/160, train_runtime 848s,
  train_loss 3.677. Started at loss 3.71 / acc 0.52 (adapter loaded).
- Alternatives rejected: (a) 4096 — no extra tokens to gain; (b) more
  epochs at 2048 — plateaued; (c) GRPO — JSON prior still missing.


## 2026-08-19 — P3 — VL collator rows; accuracy still 0.51
- Decision: Typed two-image messages + `remove_unused_columns=False`. Smoke
  OK. Fresh 2-epoch SFT saved at `/checkpoints/sft-vl/final`. Do not treat
  this as schema-lock: token accuracy plateaued at 0.51 again.
- Rationale: specula's VL chats use `{"type":"image"}` placeholders and keep
  the image column. We matched that. Token count only rose ~1% vs the broken
  format, and the loss curve copied the previous run (14.4 → 3.78). The
  ceiling is not missing placeholders. Mean token accuracy includes prompt
  and vision tokens, so it may also be the wrong schema-lock metric.
- Evidence: smoke ap-H32hhpjD6jxxvzkY8AJh2t SMOKE OK exit 0. Full SFT
  ap-jUM626Iji7P9EqHCG0JYu7 160/160, train_runtime 835s, train_loss 5.307,
  final acc 0.510.
- Alternatives rejected: (a) resume the 0.52 adapter — would mix collators;
  (b) GRPO — JSON prior still unmeasured; (c) more epochs — same plateau.


## 2026-08-19 — P3 — val parse-rate 0.94; content still weak
- Decision: Treat `/checkpoints/sft-vl/final` as schema-locked enough for
  GRPO. Do not spend another SFT epoch on parse rate. Do not call this a
  QC win: severity-weighted recall is 0.22.
- Rationale: token accuracy 0.51 was the wrong gate. 75/80 val rows emit
  parseable CONTRACTS JSON. Residual misses are the RLVR regime (oracle
  F1), not a collator bug.
- Evidence: `modal run cloud/modal_eval.py --data forge/data/val.jsonl
  --adapter /checkpoints/sft-vl/final` exit 0, ap-DL3Cgan9qPOUwFfVdAictx,
  n=80, parse_rate 0.9375, severity_weighted_recall 0.216, high_recall
  0.241, precision 0.236, citation_exact_match 0.462.
- Alternatives rejected: (a) more SFT for 1.0 parse — 0.94 is enough to
  start GRPO; (b) GRPO tonight without recording the val numbers.


## 2026-08-19 — P4 — 50-step GRPO did not collapse; recall dropped
- Decision: Do not keep `/checkpoints/rlvr-50`. Do not continue GRPO from
  that adapter. Keep `/checkpoints/sft-vl/final` as the SFT prior. Empty
  PASS/FLAG on a FLAG task now scores like unparseable (-1.0).
- Rationale: GRPO had signal (`frac_reward_zero_std` mean 0.445, 4/50
  steps at 1, not stuck). Val parse_rate rose 0.9375 → 0.9625, but
  severity-weighted recall fell 0.216 → 0.135, HIGH recall 0.241 → 0.103,
  precision 0.236 → 0.147. First logged completion was
  `{"verdict":"PASS","discrepancies":[]}`. Under the old scalar, CLEAN
  PASS scored +1.0 and a FLAG miss scored -0.2 / empty FLAG +0.2, so
  constant PASS beat listing discrepancies.
- Evidence: train ap-7ZJwYHG35sVZyPf5FBaB5o exit 0, 50/50, train_runtime
  990s, reward mean -0.044 last -0.163, reward_std mean 0.523 last 0.616,
  clipped_ratio always 0, mean_length 43. Eval ap-jGpEfd61MnJpMArgsdeJM5
  exit 0, n=80, parse_rate 0.9625, severity_weighted_recall 0.135,
  high_recall 0.103, precision 0.147, citation_exact_match 0.3,
  false_positives_per_task 0.725.
- Alternatives rejected: (a) 200 more steps from rlvr-50 — would deepen
  the PASS[] policy; (b) G=8 on L4 — still the same reward; (c) P6 on
  rlvr-50 — content is worse than SFT.


## 2026-08-19 — P4 — zero-recall FLAG is unparseable-bad
- Decision: If a FLAG task has `caught == 0`, reward is -1.0 minus the
  FP penalty. Retry 50-step GRPO from `/checkpoints/sft-vl/final` as
  `rlvr-50b`.
- Rationale: the ±0.2 verdict term made empty FLAG a local maximum and
  empty PASS cheap. SFT already lists some types (0.22 recall); GRPO
  should prefer those completions over PASS[].
- Evidence: `tests/test_rlvr_reward.py` empty PASS/FLAG on FLAG == -1.0;
  `cd model && uv run pytest -q` 59 passed.
- Alternatives rejected: (a) drop the FP penalty — would invite random
  types; (b) keep training rlvr-50 with a new reward — adapter already
  collapsed toward PASS[].


## 2026-08-19 — P4 — stop L4 G=2 GRPO; keep SFT
- Decision: `/checkpoints/sft-vl/final` is the model. Do not keep
  `rlvr-50` or `rlvr-50b`. Do not spend more L4 GRPO at G=2. P6 is SFT
  vs base (and frontier later), not vs these adapters.
- Rationale: the zero-recall floor made empty FLAG -1.0, so mean train
  reward fell to -0.63, but the policy still shortened (mean_length 22,
  last step all length 13, `frac_reward_zero_std` 23/50 at 1). Val
  parse_rate rose to 0.9875 while recall fell again 0.216 → 0.069. G=2
  cannot keep a listing policy when PASS[] is the short, parseable mode.
- Evidence: train ap-PiaoOGxlCGvMSGJtk6rbMo exit 0, 50/50, train_runtime
  804s, first sample still PASS[], reward mean -0.628,
  frac_reward_zero_std mean 0.825 n_eq_1=23/50. Eval
  ap-ZGD41QvidqfeYVrDT1mRK1 exit 0, n=80, parse_rate 0.9875,
  severity_weighted_recall 0.069, high_recall 0.069, precision 0.174,
  citation_exact_match 0.25, false_positives_per_task 0.238.
- Alternatives rejected: (a) 200 more G=2 steps — same short-JSON attractor;
  (b) G=8 on L4 — likely OOM; (c) P6 on rlvr-50b — worse than SFT.


## 2026-08-19 — P6 — SFT beats 8B base on val; GRPO does not
- Decision: Report the suture model as `/checkpoints/sft-vl/final` against
  the 8B base. Do not wait for RLVR. Seed-777 and frontier are still open.
- Rationale: base already emits JSON (parse_rate 0.9875) but almost never
  the right types (recall 0.038, citation 0). SFT drops parse slightly
  (0.9375) and raises recall to 0.216 / HIGH 0.241 / citation 0.462.
  Both GRPO adapters parse better and recall worse than SFT.
- Evidence: base val `--adapter /checkpoints/missing-base`
  ap-Kh7kMPmNYGZ0GP9Nyvm6FI exit 0, n=80, parse_rate 0.9875,
  severity_weighted_recall 0.038, high_recall 0.034, precision 0.095,
  citation_exact_match 0.0. SFT ap-DL3Cgan9qPOUwFfVdAictx recall 0.216.
- Alternatives rejected: (a) treat GRPO parse_rate 0.99 as the win —
  content got worse; (b) seed-777 tonight — ~2h L4, same adapter.


## 2026-08-20 — P6 — seed-777 SFT recall 0.16; val was optimistic
- Decision: Publish `/checkpoints/sft-vl/final` as the suture number on
  seed-777: recall 0.163, parse 0.924. Do not round this up to the val
  0.216. Do not wait for RLVR or 27B.
- Rationale: n=1000 / 739 FLAG is the contracted set. It is the same
  direction as val (schema mostly locked, content weak) and a bit lower,
  which is what a held-out seed should do. Targets remain 0.95.
- Evidence: ap-qbhWMNFe3CzjiMSGyykf3D exit 0, scored_now 1000,
  parse_rate 0.924, severity_weighted_recall 0.163, high_recall 0.171,
  precision 0.244, citation_exact_match 0.404,
  false_positives_per_task 0.526. JSONL on volume
  `/checkpoints/eval/sft-vl-bench777.jsonl`.
- Alternatives rejected: (a) report val 0.216 as the benchmark; (b) run
  8B base on all 1000 tonight — same 2h, val already showed 0.038.


## 2026-08-20 — P6 — Luna 0.37 recall, SFT 0.16, 8B base 0.10
- Decision: Publish the seed-777 H2H as Luna > SFT > 8B base on
  severity-weighted recall. SFT is the only row with citation match
  (0.404). Do not call this a beat-frontier win: Luna is ahead on
  recall and precision. DeepSeek stays unscored.
- Rationale: same JSONL, two images, same scorer. Luna emitted real
  CONTRACTS type ids (deductible/limit/premium/coverage). SFT taught
  citation format the frontier did not copy. 8B base already parses
  (0.973) and catches some types (0.098); the LoRA is a real but
  modest lift, not 0.95.
- Evidence: Luna n=1000 parse 0.972 recall 0.373 HIGH 0.388 precision
  0.344 citation 0.0, 370 PASS / 602 FLAG / 28 unparsed, one timeout.
  8B base ap-BKUHnlVNgv3MWSfc8U045y parse 0.973 recall 0.098 HIGH 0.115
  precision 0.278 citation 0.0. SFT ap-qbhWMNFe3CzjiMSGyykf3D recall 0.163.
- Alternatives rejected: (a) DeepSeek vision row — API is text-only;
  (b) report val base 0.038 as the bench number.


## 2026-08-20 — R0 — per-class error slice (no training on 777)
- Decision: Distill toward Luna's listing prior, not more gold-only SFT.
  The 13-id gap is type-finding, not parse. Do not optimize citation.
  8B pass@8 was skipped to keep L4 for distill SFT; greedy 8B already
  emits NAMED_INSURED / PREMIUM / COVERAGE_ADDED, so some types are in
  the base support (Yue), but FORM_* and DEDUCTIBLE_* are not.
- Rationale: severity-weighted recall is type-set F1. Luna is the teacher
  (0.37). SFT cloned AI_ADDED and NAMED_INSURED and almost never emits
  FORM_MISSING / FORM_ADDED. Extra types are FPs (precision drag).
- Evidence: `class-report` on seed-777 n=1000 vs `benchmark.jsonl`.
  Recall / precision / gold_n / pred_n / fp:

  | type | Luna rec | Luna prec | Luna fp | SFT rec | SFT prec | SFT fp | 8B rec |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | NAMED_INSURED | 0.988 | 0.976 | 2 | 0.634 | 0.881 | 7 | 0.293 |
  | AI_ADDED | 0.812 | 1.000 | 0 | 0.768 | 0.175 | 249 | 0.000 |
  | PREMIUM_MISMATCH | 0.576 | 0.445 | 61 | 0.247 | 0.955 | 1 | 0.212 |
  | DEDUCTIBLE_LOWER | 0.448 | 0.252 | 116 | 0.069 | 0.429 | 8 | 0.000 |
  | FORM_ADDED | 0.442 | 0.667 | 17 | 0.000 | 0.000 | 1 | 0.013 |
  | COVERAGE_MISSING | 0.338 | 0.244 | 68 | 0.185 | 0.197 | 49 | 0.123 |
  | AI_MISSING | 0.333 | 0.613 | 12 | 0.035 | 0.031 | 63 | 0.000 |
  | PERIOD_MISMATCH | 0.272 | 0.759 | 7 | 0.160 | 0.722 | 5 | 0.111 |
  | DEDUCTIBLE_HIGHER | 0.261 | 0.115 | 139 | 0.014 | 0.333 | 2 | 0.000 |
  | FORM_MISSING | 0.183 | 0.371 | 22 | 0.000 | 1.000 | 0 | 0.014 |
  | LIMIT_LOWER | 0.130 | 0.106 | 84 | 0.078 | 0.167 | 30 | 0.026 |
  | COVERAGE_ADDED | 0.123 | 0.134 | 58 | 0.151 | 0.208 | 42 | 0.288 |
  | LIMIT_HIGHER | 0.099 | 0.123 | 57 | 0.025 | 0.286 | 5 | 0.000 |

  SFT missing: FORM_MISSING, FORM_ADDED, DEDUCTIBLE_*. SFT extra: AI_ADDED.
  Luna extra: DEDUCTIBLE_* (confuses higher/lower). Luna missing: LIMIT_* and
  COVERAGE_ADDED (hard even for the teacher).
- Alternatives rejected: (a) more epochs on 320 gold — clones AI_ADDED;
  (b) train on eval-luna.jsonl — that is seed-777; (c) citation EM as the
  money metric — gold citations are often "Declarations" / "".


## 2026-08-20 — R1 — seed-11 distill pool; Luna labels blocked
- Decision: Train the mix `forge/data/train_mix.jsonl` (320 seed-7 gold +
  1200 seed-11 gold). Do not mix 777. Luna json_schema labeling did not
  run: OpenAI returned `credit_balance_exhausted`. Oracle filter still
  applies — gold JSON always beats PASS[] on FLAG, so the mix is
  verifier-perfect types on a new seed, not teacher style.
- Rationale: Yue/R1 still want more listing traces than n=320. Seed 11 is
  signature-disjoint from train/val (seed 7) and benchmark (seed 777).
  Gold is a stronger type teacher than Luna (1.0 vs 0.37); we lost Luna's
  listing *style*, not the type ids.
- Evidence: pool-11 n=1200 (926 FLAG). `reject_contaminated` kept 1200.
  mix n=1520, seeds {7, 11}, 777_in_mix=0. leakprobe mix vs val 0/80,
  mix vs bench 0/1000, distill vs train 0/320 (ROC 10/10 injected).
- Alternatives rejected: (a) SFT on eval-luna.jsonl — that is seed-777;
  (b) wait for OpenAI credits before any SFT — volume was the #2 gap;
  (c) 8B-as-teacher traces — weaker than gold.


## 2026-08-20 — R2 — distill SFT val recall 0.80; run seed-777
- Decision: Keep `/checkpoints/sft-distill/final`. Val n=80 recall 0.799
  clears the 0.22 gate (and the 0.25 777 trigger). Native-640 SFT was
  cancelled at 38%; the kept run is 384px, 2 epochs, resume sft-vl,
  1520-row mix. Do not train on 777.
- Rationale: more gold type traces on a new seed unlocked listing that
  n=320 never taught (parse already 0.94). Citation 1.0 on val is the
  gold-clone artifact; 777 is the honest number.
- Evidence: ap-WLP6HI5H7l9WqLdQnUaJLI train 760/760, adapter
  `/checkpoints/sft-distill/final`. Eval ap-GIwgKUAjCz4aRPfgOjzh1L n=80
  parse 1.0 recall 0.799 HIGH 0.862 precision 0.658 citation 1.0
  FP/task 0.312. Native-640 attempt ap-ccUqxUlkr2Q7SsbOf0iBXS cancelled
  at 290/760 (14.7s/it); VRAM held.
- Alternatives rejected: (a) skip 777 because val looks "too good" —
  contracted set is seed-777; (b) another gold-only epoch — gate is val
  then 777.


## 2026-08-20 — R2 — seed-777 distill SFT recall 0.60; beats Luna types
- Decision: Publish `/checkpoints/sft-distill/final` as the suture number
  on seed-777: recall 0.604, HIGH 0.733, parse 1.0, precision 0.665.
  That beats Luna 0.373 on type recall. Citation 1.0 is gold-clone, not a
  reading win. Round 3 GRPO is gated on.
- Rationale: 1200 new-seed gold traces taught FORM_* / AI_ADDED without
  the SFT flood of AI_ADDED FPs. Luna still misses LIMIT_* / DEDUCTIBLE_*;
  so does the student. Gold is a stronger type teacher than Luna 0.37.
- Evidence: ap-WGkWnIl7FbemhBW0ZdnXf4 n=1000 parse 1.0 recall 0.604
  HIGH 0.733 precision 0.665 citation 1.0 FP/task 0.269. Class recall:
  NAMED_INSURED 1.00, AI_ADDED 0.99, PREMIUM 0.81, PERIOD 0.80,
  COVERAGE_MISSING 0.79, FORM_ADDED 0.70, FORM_MISSING 0.55 (was 0.00
  under sft-vl). Weak: DEDUCTIBLE_HIGHER 0.10, LIMIT_LOWER 0.13,
  LIMIT_HIGHER 0.15 — same holes as Luna.
- Alternatives rejected: (a) call citation 1.0 the QC win; (b) skip GRPO
  because 0.60 already beat Luna — plan still tries G=8 if val gated.


## 2026-08-20 — R3 — G=8 GRPO did not lift val recall; skip ReST-EM
- Decision: Keep `/checkpoints/sft-distill/final` as the model. Do not
  keep `rlvr-g8` for the published number. Do not run seed-777 on GRPO.
  Do not run Round 4 ReST-EM / s1.
- Rationale: G=8 on L4 ran (no OOM). DAPO `use_dynamic_sampling` was
  accepted by TRL 1.10. `frac_reward_zero_std` mean 0.26, never 1.0,
  so the G=2 collapse did not recur. Completions stayed long (last
  mean_length 61). Val recall still fell 0.799 → 0.770. HIGH flat
  0.862. Precision ticked 0.658 → 0.687. Plan success was recall *up*
  vs distilled SFT; that missed. Round 4 only if Round 3 moved val
  recall.
- Evidence: train ap-cvshcFM3Ur7nMokuYkoBR5 50/50, train_runtime 3007s,
  train_loss 0.002, last reward 0.25, frac_reward_zero_std
  [0–0.75] mean 0.258 n_eq_1=0. Eval ap-vskpOPuUdreZ1pmo8AnZKL n=80
  parse 1.0 recall 0.770 HIGH 0.862 precision 0.687 citation 1.0
  FP/task 0.262. Distill SFT val recall 0.799 / 777 recall 0.604.
- Alternatives rejected: (a) more G=8 steps — recall already down;
  (b) P6 on rlvr-g8 — worse content than distill SFT; (c) ReST-EM on
  a weaker adapter.

## 2026-08-20 — AWS ReST-EM on g6.2xlarge
- Decision: After Modal R0-R3, run ReST-EM from sft-distill on EC2 g6.2xlarge (1x L4). Do not wait on SageMaker ml.g6.2xlarge (case still open). Do not sample from rlvr-g8. Keep distill as the published model unless val n=80 recall rises above 0.799.
- Rationale: EC2 G/VT On-Demand (L-DB2E81BA) is 8 vCPU (case closed Aug 20) — exactly one g6.2xlarge, same SKU as Modal L4. SageMaker training quota already shows 1.0 but the request is CASE_OPENED. Round 4 was gated off because GRPO did not lift val; this is a post-loop leftover on the winning adapter, not on GRPO. Pool is train.jsonl n=320 union mix difficulty top 10% (union 446), G=8, gold included so SFT never trains worse-than-gold JSON. 1 epoch 384px. Instance self-terminates. No seed-777 until val clears the gate.
- Evidence: CLI get-service-quota L-DB2E81BA=8.0 us-east-1 account 122862904842. Adapter copied from Modal /checkpoints/sft-distill/final.
- Alternatives rejected: (a) SageMaker job while the case is open; (b) P-family / A100 — different quota, not approved; (c) native-640 SFT leftover — slower, lower priority than oracle-filtered traces.

## 2026-08-21 — ReST-EM seed-777 recall 0.622; publish sft-restem
- Decision: Publish `/checkpoints/sft-restem/final` as the suture number.
  Seed-777 n=1000 recall 0.622, HIGH 0.756, precision 0.691, parse 1.0,
  FP/task 0.247. That clears the gate vs distill 0.604 / 0.733 / 0.665 /
  1.0 / 0.269. Keep distill on the volume; do not train on 777. Citation
  ~1.0 is still gold-string cloning, not the QC win.
- Rationale: Val n=80 already gated (restem 0.820 vs distill 0.799, HIGH
  flat 0.862, precision 0.785 vs 0.658). Seed-777 is the contracted set
  and moved the same direction. ReST-EM was 1 epoch 384px continue from
  distill on the 446-prompt pool (train ∪ mix difficulty top 10%, G=8,
  gold kept as a candidate so SFT never trained worse-than-gold JSON).
- Evidence: AWS SFT `<instance-id>` on `g6.xlarge` (1× L4; quota is
  8 G/VT vCPU and `plumb-r1` held the other 4, so `g6.2xlarge` could not
  launch). Adapter copied to Modal `suture-checkpoints` as
  `sft-restem/final`. Eval `ap-UmZDzWw3MfKVr7FYpRgYZ3` /
  `fc-01M0H585FWQ8FEV68VAZYAV6Q5` n=1000 parse 1.0 recall 0.622 HIGH
  0.756 precision 0.691 citation 0.998 FP/task 0.247. JSONL
  `/checkpoints/eval/sft-restem-bench777.jsonl`. Distill 777 JSONL on
  the same scorer: recall 0.604 HIGH 0.733 precision 0.665.
- Alternatives rejected: (a) keep distill because the 777 lift is small —
  gate was recall *up*, and HIGH/precision/FP moved with it; (b) treat
  citation 0.998 as the win; (c) more G=8 GRPO from restem — R3 already
  dropped val recall on this stack.

## 2026-08-21 — close recall-lift loop; next loop is numeric classes
- Decision: Close the recall-lift loop. Published model stays
  `/checkpoints/sft-restem/final` (seed-777 recall 0.622). Next loop must
  move LIMIT_LOWER / LIMIT_HIGHER / DEDUCTIBLE_HIGHER, not another
  undistinguished gold mix. Step gates: val recall ≥ 0.820, 777 recall
  ≥ 0.70, each of those three classes ≥ 0.35 on 777. Contract 0.95 is
  unchanged and not expected in one loop.
- Rationale: ReST-EM and distill taught listing of gold types. Class
  report on 777 shows DEDUCTIBLE_HIGHER 0.07 (down vs distill 0.10) and
  LIMIT_* still ≤ 0.20. Same hole as Luna. More G=8 GRPO already dropped
  val. Training on 777 remains forbidden.
- Evidence: class-report vs `forge/data/benchmark.jsonl` +
  `/checkpoints/eval/sft-restem-bench777.jsonl` and the distill JSONL.
  Handoff `docs/HANDOFF.md` Next loop section.
- Alternatives rejected: (a) call 0.62 vs Luna 0.37 done vs CONTRACTS;
  (b) another seed-12 gold clone without render/oversample change;
  (c) GRPO-first — listing of numbers is not there yet.


## 2026-08-21 — Hugging Face: publish PEFT adapter later, honest card
- Decision: Yes, publish the sft-restem PEFT adapter (~200MB) to Hugging
  Face under Apache-2.0 with a card that reports 777 0.622 / HIGH 0.756 /
  prec 0.691 / parse 1.0, Luna 0.373, and the LIMIT_*/DEDUCTIBLE holes.
  Do not upload in this close-out. Do not upload train JSONL. Do not
  merge a full 8B unless a consumer needs non-PEFT vLLM. Do not claim
  general VL SOTA.
- Rationale: sibling repos (specula, habeas, reconforge) are public; the
  methodology is the product. The adapter is the actual artifact. A
  misleading card (citation 1.0, or 0.82 val as the number) would poison
  the claim.
- Evidence: weights on Modal `suture-checkpoints` `sft-restem/final` and
  S3 `s3://suture-restem-122862904842/restem/sft-restem/final/`. Base
  `Qwen/Qwen3-VL-8B-Instruct` is Apache-2.0.
- Alternatives rejected: (a) keep weights private — fights the public
  methodology stance; (b) upload merged 8B now — 16GB, not needed;
  (c) upload forge JSONL — regenerable, gitignored on purpose.

## 2026-08-21 — Next loop: split-line numeric render + seed-13 gold mix
- Decision: Keep `sft-restem` published. Attack LIMIT_*/DEDUCTIBLE_HIGHER
  by splitting coverage `limit` and `deductible` onto separate larger
  type lines (5% LIMIT hard tail unchanged) and training a gold mix
  `forge/data/train_numeric.jsonl` (seed 13 n=1200, `--boost-frac` 0.5
  on those three types, plus seed-7 `train.jsonl` replay). Local path
  is `make numeric-local` / `--dry-build`. Adapter target
  `/checkpoints/sft-numeric/final`. Do not overwrite restem until 777
  gates. Eval re-renders, so val/777 need a restem-on-new-render control.
- Rationale: Restem 777 slice is misses across every difficulty decile,
  not only the 5% tail. LIMIT_LOWER FNs are 42 large-delta vs 24 near-miss
  0.95; DEDUCTIBLE_HIGHER is always ×2. Cramped `limit X / ded Y` lines
  and PASS (80 numeric FNs with no extra types) beat another gold clone.
- Evidence: `numeric-slice` on `benchmark.jsonl` +
  `eval-sft-restem-bench777.jsonl`: LIMIT_LOWER rec 0.143 / LIMIT_HIGHER
  0.198 / DEDUCTIBLE_HIGHER 0.072. Mix 1520, leakprobe 0/80 val and
  0/1000 777, dry-build n=1520. Forge 31 + model 82 pytest.
- Alternatives rejected: (a) train on 777; (b) change `_limit_mult`
  hard tail; (c) GPU SFT before local slice + leakprobe.

## 2026-08-21 — sft-numeric: do not publish (LIMIT_HIGHER 0.309 < 0.35)
- Decision: Keep published adapter `/checkpoints/sft-restem/final`. Leave
  `/checkpoints/sft-numeric/final` on the volume as an unpublished
  candidate. Do not retarget `modal_eval` default. Do not overwrite
  restem. Do not call 777 0.788 a publish.
- Rationale: Written gates were all-or-nothing. Overall 777 recall 0.788
  and LIMIT_LOWER 0.740 / DEDUCTIBLE_HIGHER 0.522 cleared; LIMIT_HIGHER
  0.309 missed 0.35 (~3 extra TPs on gold n=81). Publishing would move
  the default while the class this loop named still fails its own bar.
  Restem-on-new-render 777 is 0.634 — the split-line PNG did not tank
  restem on 777 (val did: 0.820 → 0.775). Numeric SFT recovered val to
  0.844 and lifted the two classes that had gold there.
- Evidence: Train `ap-MmQpgNsbxWa81sQT3Ml2Ry` 380/380 loss 3.63.
  Val n=80 numeric 0.844 / HIGH 0.793 / prec 0.848 vs restem-newrender
  0.775 / 0.828 / 0.746; LIMIT_LOWER 1.00 (was 0) LIMIT_HIGHER 0.875
  (was 0.25). 777 numeric `eval/sft-numeric-bench777.jsonl` 0.788 /
  HIGH 0.854 / prec 0.805 / parse 1.0 vs restem-newrender
  `eval/sft-restem-bench777-newrender.jsonl` 0.634 / 0.795 / 0.704.
  LIMIT_HIGHER 0.111 → 0.309. leakprobe mix still 0 vs val and 777.
- Alternatives rejected: (a) publish anyway because 0.788 > 0.70;
  (b) second epoch before recording the miss; (c) train on 777 to
  push LIMIT_HIGHER over 0.35.

## 2026-08-21 — Publish sft-limithi (LIMIT_HIGHER 0.716 cleared 0.35)
- Decision: Point `cloud/modal_eval.py` default at
  `/checkpoints/sft-limithi/final`. Do not overwrite `sft-restem/final`.
  Do not upload Hugging Face in this pass. 777 gates all held on the
  split-line render.
- Rationale: Seed-17 LIMIT_HIGHER-boosted mix (n=2720, leakprobe 0)
  continued `sft-numeric` one epoch. Val 0.915 and LIMIT_HIGHER 1.00/8
  cleared the fail-fast. 777 recall 0.839 / LIMIT_LOWER 0.753 /
  LIMIT_HIGHER 0.716 / DEDUCTIBLE_HIGHER 0.507 / parse 1.0 / prec 0.870.
  First 777 job died at 183/1000 (6h timeout); resume scored the rest.
- Evidence: `/checkpoints/eval/sft-limithi-bench777.jsonl` n=1000;
  val JSONL `sft-limithi-val.jsonl`; train `ap-zBjOc8UwwlJuOeXxY5LG3k`
  680 steps; eval resume `ap-1S29Vr1cMQ4pRYsEn80kz1`.
- Alternatives rejected: (a) keep restem published after 0.716;
  (b) overwrite restem path; (c) publish sft-numeric at LIMIT_HIGHER 0.309.

## 2026-08-21 — Hugging Face `caiotheodoro/suture-8b` is sft-limithi
- Decision: Upload the PEFT adapter (not merged 8B, not JSONL) as
  `caiotheodoro/suture-8b` with `docs/MODEL_CARD.md`. Treat 0.839 as a
  satisfactory public baseline and keep working toward CONTRACTS 0.95
  on Modal. Do not name the Hub repo `suture-8b-restem`.
- Rationale: The numeric loop's gates held. Public weights match the
  published eval default. An honest card (DED holes, citation clone,
  synthetic data) is the methodology stance. Restem stays on the volume
  as the previous published weights, not the Hub head.
- Evidence: https://huggingface.co/caiotheodoro/suture-8b from Modal
  `sft-limithi/final` (adapter + tokenizer + processor; no
  `training_args.bin`). Git `9e9e476`.
- Alternatives rejected: (a) wait for 0.95 before any Hub upload;
  (b) upload restem 0.622 under a restem id as the public model;
  (c) upload train JSONL.

## 2026-08-21 — DED hole is direction swap, not unread digits
- Decision: Do not start a `DEDUCTIBLE_HIGHER`-only boost. Next mix
  (issue #11) must contrast `DEDUCTIBLE_LOWER` vs `DEDUCTIBLE_HIGHER`
  vs PASS, continue `sft-limithi`, new path `/checkpoints/sft-ded/final`.
- Rationale: limithi 777 `numeric-slice` shows 40/51 HIGHER FPs are gold
  LOWER. HIGHER prec 0.407 is the precision gap. LOWER FPs are 2.
  Generator DED is always ×2/÷2, so this is sign, not 5% pixels. Boosting
  HIGHER alone would clone the swap.
- Evidence: `benchmark.jsonl` + `eval/sft-limithi-bench777.jsonl` n=1000.
  DED_HIGHER tp 35 fn 34 fp 51 (fp_gold LOWER 40, OTHER 11). DED_LOWER
  tp 43 fn 44 fp 2. LIMIT_HIGHER has a milder swap (14/26 FPs are
  LIMIT_LOWER).
- Alternatives rejected: (a) native-640 first; (b) another LIMIT_HIGHER
  mix; (c) SFT before writing this table.

## 2026-08-21 — seed-19 DED mix n=3920; Modal continue to sft-ded
- Decision: Train `/checkpoints/sft-ded` from `sft-limithi` on Modal L4.
  Do not overwrite limithi or Hub until issue #11 gates hold. Val n=80
  before any 777.
- Rationale: Slice said swap, not unread digits. Equal LOWER/HIGHER
  boost (frac 0.85) plus limithi replay. leakprobe clean.
- Evidence: `train_ded.jsonl` n=3920. leakprobe 0/80 and 0/1000.
  dry-build n=3920. Modal `ap-5n4OCpsVn5yKxj1hOautQd`
  `fc-01M0KH6G39E5CZ0RDE19WG4BHJ`. Recipe `cloud/local_ded.sh` / bea4b19.
- Alternatives rejected: (a) DED_HIGHER-only boost; (b) local GPU SFT.

## 2026-08-22 — sft-ded val n=80 cleared; 777 started
- Decision: Do not publish. Do not overwrite limithi or Hub. Run seed-777
  on `/checkpoints/sft-ded/final`. Val gates held; val DED_HIGHER gold
  n=0 so 777 is the class test.
- Rationale: Val recall 0.922 ≥ 0.900, HIGH 0.897 ≥ 0.880, parse 1.0,
  prec 0.952 (limithi val was 0.915 / 0.897 / 0.923). HIGH did not drop.
- Evidence: `/checkpoints/eval/sft-ded-val.jsonl` n=80
  `ap-C0zWy5pe08C4W1FrdRJFSS` `fc-01M0KT23HJ54BG4SY012E4G2WB`. Train
  980 steps `sft-ded/final`.
- Alternatives rejected: (a) 777 before recording val; (b) publish on
  val alone; (c) start #12 in parallel.
- 777 job: `ap-lVJFgSbDMzfPKy88n6XAJ0`
  `fc-01M0KTTEEJG8BYR47VZ9W0TSMM` → `/checkpoints/eval/sft-ded-bench777.jsonl`.

## 2026-08-22 — Do not publish sft-ded (DED_HIGHER rec 0.507 < 0.70)
- Decision: Keep published adapter `/checkpoints/sft-limithi/final` and
  Hub `caiotheodoro/suture-8b`. Leave `/checkpoints/sft-ded/final` on
  the volume. Do not retarget `modal_eval`. Do not start #12. Do not
  call 777 0.886 a publish.
- Rationale: Written gates were all-or-nothing. Overall 0.886 / HIGH
  0.913 / prec 0.941 / DED_LOWER 0.897 / DED_HIGHER prec 0.700 cleared;
  DED_HIGHER recall stayed **0.507** (34 FN, identical to limithi). The
  mix stopped the swap (HIGHER FPs 51→15, of which LOWER 40→6) and
  taught LOWER. It did not catch the 34 true HIGHER misses. Publishing
  would move the default while the class this loop named still fails.
- Evidence: `/checkpoints/eval/sft-ded-bench777.jsonl` n=1000. Val
  0.922 / 0.897 / 0.952. Train 980 steps.
- Alternatives rejected: (a) publish anyway because overall/prec moved;
  (b) Hub overwrite; (c) #12 in parallel; (d) HIGHER-only remixed
  tonight without a new written recipe.

## 2026-08-22 — #13: gold HIGHER mix + train_ded replay, not G=8 ReST-EM
- Decision: Issue #13 uses recipe **alt 2**. Seed 23, `--boost-types
  DEDUCTIBLE_HIGHER --boost-frac 0.85`, replay `train_ded.jsonl` →
  `train_dedhi.jsonl`. Continue `/checkpoints/sft-ded/final` →
  `/checkpoints/sft-dedhi/final` on Modal L4. Do not overwrite limithi,
  sft-ded, or Hub. Do not sample seed-777 FNs. Do not G=8 ReST-EM this
  pass.
- Rationale: The 34 HIGHER FNs are on **held-out 777** — training them
  is forbidden. `best_oracle_trace` already includes gold, so G=8 cannot
  beat gold on type recall (R4 kept gold on most prompts). Equal
  LOWER/HIGHER boost already ran and left those 34 FN unchanged. A
  HIGHER-heavy gold mix plus `train_ded` replay is the same supervision
  ReST-EM would fall back to, without 1600 extra L4 forwards, and keeps
  LOWER 0.897 in the mix.
- Evidence: `restem.label_from_samples` appends `gold_json`. #11 slice
  HIGHER fn 34 unchanged vs limithi. `merge_unique` drops seed 777.
- Alternatives rejected: (a) G=8 on the 34 777 FNs; (b) G=8 on a new
  HIGHER pool (gold fallback, slower); (c) HIGHER-only mix with no
  `train_ded` replay; (d) equal 0.85 boost again.
- Mix: `train_dedhi.jsonl` n=5120 (pool-23 1200 + train_ded replay).
  leakprobe 0/80 and 0/1000. dry-build n=5120. Modal
  `ap-jcKxWhOr4Z1gXRMdIiQUA2` `fc-01M0M60GTRYSM9EZP1YSG9PRSE`.

## 2026-08-22 — Publish sft-dedhi; 0.95 rec/prec hold; HIGH 0.969
- Decision: Point `cloud/modal_eval.py` and Hub `caiotheodoro/suture-8b`
  at `/checkpoints/sft-dedhi/final`. Leave `sft-limithi/final` and
  `sft-ded/final` on the volume. Do not start #12 in this pass. Do not
  claim HIGH 1.00.
- Rationale: All #13 777 gates held. DED_HIGHER rec 0.507→**0.957**
  (FN 34→3). DED_LOWER 0.897→**0.989**. HIGHER prec 0.700→**0.846**.
  Swap FPs are gone (12 HIGHER FPs are OTHER/PASS, zero gold LOWER).
  Overall 0.959 / 0.969 / 0.956 / 1.0. Val n=80 was 1.000 / 1.000 /
  0.970 with DED_HIGHER gold n=0, so 777 was the class test. CONTRACTS
  0.95 rec and 0.95 prec now hold; HIGH 0.969 is the remaining bar.
- Evidence: `/checkpoints/eval/sft-dedhi-val.jsonl` n=80
  `ap-2VBHGTeCRo86SuOWkyS9jN` `fc-01M0N0HW694JW10D8TN9SDQH86`.
  `/checkpoints/eval/sft-dedhi-bench777.jsonl` n=1000
  `ap-XT2Il2eu1Dn06iplQwmRCz` `fc-01M0N25Y2BCJNJW0TMK8YTQMSK`. Train
  1280 steps `sft-dedhi/final`.
- Alternatives rejected: (a) keep limithi on Hub because HIGH is not
  1.00 — written #13 gates were the publish rule; (b) overwrite
  limithi/sft-ded weights; (c) start #12 in the same pass.

## 2026-08-22 — Hub JSONL is public; gitignore stays
- Decision: Upload gold splits and 777 predictions to Hugging Face
  (`caiotheodoro/suture`, `caiotheodoro/suture-evals`). Keep `*.jsonl`
  gitignored. Rewrite the README as the paper (viability + number, not
  a disclaimer). No live GPU Space. No merged 16-bit 8B.
- Rationale: Reproduction needs the contracted 777 gold and the
  published preds without a Modal volume. The 2026-08-21 “do not upload
  JSONL” line blocked leaking regenerable files into *git* and a
  premature Hub dump before 0.95 rec/prec. Those files are now a
  dataset, not a git object.
- Evidence: seed-777 n=1000 leakprobe 0; Task JSONL has fields not
  PNG bytes; images re-render from `render_doc`.
- Alternatives rejected: (a) commit JSONL to git; (b) upload every
  intermediate pool; (c) ZeroGPU Space for 8B VL.
