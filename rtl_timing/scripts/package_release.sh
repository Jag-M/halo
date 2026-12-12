#!/usr/bin/env bash
# Lay out the dataset as it is published: release/dataset/ under this folder (not part of the repository).
#   package_release.sh FINAL        FINAL is the Ministral run whose file is the final training set (m3 or m4)
set -euo pipefail
cd "$(dirname "$0")/.."
FINAL=${1:?usage: package_release.sh m3|m4|m5}
D=release/dataset
rm -rf "$D"; mkdir -p "$D"/{eval,dev,tasks,train/ministral,train/gpt-oss,teacher/gpt-oss-120b,teacher/gpt-6.2-sol,replay}
cp data/eval_all.jsonl "$D/eval/eval_all.jsonl"
cp data/dev.jsonl "$D/dev/dev.jsonl"
[ -s data/blind.jsonl ] && { mkdir -p "$D/blind"; cp data/blind.jsonl "$D/blind/blind.jsonl"; }
cp data/train_all.jsonl "$D/tasks/train_all.jsonl"
cp data/m3/new_tasks.jsonl "$D/tasks/selftrain_round1_new_tasks.jsonl"
[ -s data/m4/new_tasks.jsonl ] && [ "$FINAL" != m3 ] && cp data/m4/new_tasks.jsonl "$D/tasks/selftrain_round2_new_tasks.jsonl"
for m in m1 m2 m3 m4 m5; do
  [ -s "data/$m/sft_written.jsonl" ] || continue
  [ "$m" \> "$FINAL" ] && continue
  cp "data/$m/sft_written.jsonl" "$D/train/ministral/$m.jsonl"
done
cp "data/$FINAL/sft_written.jsonl" "$D/train/train.jsonl"            # the full training set of the released model
cp data/r3/sft_wins.jsonl "$D/train/gpt-oss/r3_own_wins.jsonl"
cp data/r5/sft_distill.jsonl "$D/train/gpt-oss/r5_distill.jsonl"
cp data/teacher/samples.jsonl "$D/teacher/gpt-oss-120b/combinational_approach.jsonl"
cp data/teacher_comb_r/samples.jsonl "$D/teacher/gpt-oss-120b/combinational_reasoning.jsonl"
cp data/teacher_seq/samples.jsonl "$D/teacher/gpt-oss-120b/sequential.jsonl"
cp data/teacher_frontier/samples.jsonl "$D/teacher/gpt-6.2-sol/weak_families.jsonl"
cp data/replay_prompts.jsonl "$D/replay/prompts.jsonl"
cp runs/replay/mbase/completions.jsonl "$D/replay/base_answers.jsonl"
if [ "$FINAL" = m5 ]; then      # the second replay set: coding, tool-calling and rule requests
  cp data/replay2_prompts.jsonl "$D/replay/prompts_set2.jsonl"
  cp runs/replay2/mbase/completions.jsonl "$D/replay/base_answers_set2.jsonl"
fi
[ -s data/blind2.jsonl ] && { mkdir -p "$D/blind"; cp data/blind2.jsonl "$D/blind/blind2.jsonl"; }
for r in m3 m4; do
  [ -d "runs/$r/stage1" ] || continue
  [ "$r" = m4 ] && [ "$FINAL" = m3 ] && continue
  n=$([ "$r" = m3 ] && echo 1 || echo 2)
  for t in 0.05 0.3 0.6; do
    mkdir -p "$D/selftrain/round$n/first_pass_t$t"
    cp "runs/$r/stage1/t$t/completions.jsonl" "runs/$r/stage1/t$t/scores.jsonl" "$D/selftrain/round$n/first_pass_t$t/"
  done
  mkdir -p "$D/selftrain/round$n/second_pass_t0.6"
  cp "runs/$r/stage2/completions.jsonl" "runs/$r/stage2/scores.jsonl" "$D/selftrain/round$n/second_pass_t0.6/"
done
cp release/DATASET_CARD.md "$D/README.md"
# no secret and no oversized surprise in what goes out
if grep -rIl -E "sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|ak-[A-Za-z0-9]{16,}|as-[A-Za-z0-9]{16,}" "$D" | head -1 | grep -q .; then echo "a key-like string is in the release folder"; exit 1; fi
du -sh "$D"; find "$D" -type f | wc -l; find "$D" -type f -name '*.jsonl' | sort | while read -r f; do printf "%8d rows  %s\n" "$(wc -l < "$f")" "${f#$D/}"; done
