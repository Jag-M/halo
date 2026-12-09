#!/usr/bin/env bash
# Sample the teacher on the sequential training tasks (reasoning saved, every answer proof-checked), build the
# distillation file from the policy's own wins plus all teacher wins, then train and evaluate run 4 on Modal.
set -uo pipefail
cd "$(dirname "$0")/.."
KEY="${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY}"
python3 -m rtlbench.teacher --tasks data/train_seq.jsonl --out data/teacher_seq --model openai/gpt-oss-120b \
  --base-url https://openrouter.ai/api/v1 --api-key "$KEY" --variants plain,three_options,area_free \
  --parallel 12 --workers 4 >> data/teacher_seq.log 2>&1
tail -1 data/teacher_seq.log
python3 -m rtlbench.distill --own data/r3/sft_wins.jsonl --teacher data/teacher/samples.jsonl,data/teacher_seq/samples.jsonl \
  --tasks data/train_all.jsonl --out data/r4/sft_distill.jsonl --per-task 2 | tr -d '\n' | sed 's/  */ /g'; echo
env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal volume put --force halo-rtl data/r4/sft_distill.jsonl /rounds/r4/sft_distill.jsonl > /dev/null 2>&1
bash scripts/train_and_eval.sh r4 configs/r4_sft_distill.yaml sft
