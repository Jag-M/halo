#!/usr/bin/env bash
# Wait for the combinational teacher re-sampling, build run 5's file (own wins plus teacher rewrites that carry
# full reasoning), then train and evaluate on Modal.
set -uo pipefail
cd "$(dirname "$0")/.."
until ! pgrep -f "out data/teacher_comb_[r]" > /dev/null; do sleep 30; done
tail -1 data/teacher_comb_r.log
python3 -m rtlbench.distill --own data/r3/sft_wins.jsonl --teacher data/teacher_comb_r/samples.jsonl,data/teacher_seq/samples.jsonl \
  --tasks data/train_all.jsonl --out data/r5/sft_distill.jsonl --per-task 2 --min-thinking 300 | tr -d '\n' | sed 's/  */ /g'; echo
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
$M volume put --force halo-rtl train/modal/r5_sft_distill.yaml /configs/r5_sft_distill.yaml > /dev/null 2>&1
$M volume put --force halo-rtl data/r5/sft_distill.jsonl /rounds/r5/sft_distill.jsonl > /dev/null 2>&1
bash scripts/train_and_eval.sh r5 configs/r5_sft_distill.yaml sft
