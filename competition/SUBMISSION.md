# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-14B-Instruct-2512-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @Jag-M
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

Ministral 3 14B is fine-tuned with Halo (SFT, LoRA on the language model, BF16, one B200) to rewrite a slow
Verilog module into one that is faster after synthesis. An answer counts only when a formal equivalence
proof passes and the critical-path delay drops by at least 2% (the longest input-to-output path of a
combinational module, the longest path between register boundaries of a clocked one), so every training row
and every score is checked by proof, not by tests. The work is in `rtl_timing/`: a checker (Yosys, ABC, rIC3 on Sky130), a task
generator over 14 circuit families, the data builders, and the eval. Training data is built in three steps:
a teacher model's proven designs; replay rows, the base model's own answers to general questions, which keep
its general ability; and two rounds of the model's own proven answers, sampled where it succeeds only some
of the time. Every run and result is in `competition/RTL_TIMING.md`.

## Result

Eval items whose rewrite is proven equivalent and has a critical path at least 2% shorter, percent of 279 items: 13.4 for the base
model, 87.0 for the tuned model. One answer per item, temperature 0.05, 12,000-token limit, mean of eval
seeds 0, 1 and 2, one B200; training seed 20261210.

- Eval seed 0: 12.2 and 86.7. Seed 1: 14.7 and 87.5. Seed 2: 13.3 and 86.7 (sampled with vLLM).
- Eval seed 0 through `rtl_timing/eval.sh` (transformers sampling): 14.3 and 88.2.
- Combinational items (200): 18.3 and 89.0. Sequential items (79): 0.8 and 81.9.
- Development set, 143 unseen items, seeds 1 and 2: 5.2 and 90.6.
- Blind set, 300 unseen tasks used for no decision, 3 seeds: 5.1 and 86.2.
- General ability, percent correct on 564 non-Verilog questions, 3 seeds: 85.9 and 87.2.

## How to reproduce

```bash
bash rtl_timing/eval.sh <model> <seed>
```

One GPU and the Halo training image; no token. It installs the prebuilt proof tools, samples the 279 eval
items, proof-checks them and prints the score. Measured on one B200: 15 minutes for the tuned model, and
longer for the base model, whose answers are longer.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The tasks come from 14 generated circuit families; the model has not been shown to rewrite arbitrary
designs. Delay is ABC static timing on Sky130 with no wire-load model, at the RTL level. Weakest families:
prefix_scan (60%), fir (67%) and retime (76%). The tuned model was chosen over the previous run on the
development set, so that set is not a blind test for it.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Jag-M, 2026-12-02
