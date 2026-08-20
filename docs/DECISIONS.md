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
