#!/usr/bin/env bash
# Ministral 3 14B smoke test of the whole chain on one Modal B200: six SFT steps on the run's own data, save
# the adapter, fold it into the base, serve the base and the merged model with vLLM, sample 8 eval items from
# each, proof-check here. Nothing from it is kept as a result.
set -uo pipefail
cd "$(dirname "$0")/.."
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
$M volume put --force halo-rtl train/modal/m1_sft_written.yaml /configs/m1_sft_written.yaml > /dev/null 2>&1 || { echo "config upload failed"; exit 1; }
$M volume put --force halo-rtl data/m1/sft_written.jsonl /rounds/m1/sft_written.jsonl > /dev/null 2>&1 || { echo "data upload failed"; exit 1; }
(cd train && $M run --detach modal_train.py --config configs/m1_sft_written.yaml --method sft --merge checkpoints/m-smoke \
  --extra "--max_steps=6 --save_strategy=steps --save_steps=6 --output_dir=/mnt/halo/checkpoints/m-smoke") > runs/modal_m_smoke.log 2>&1 \
  || { echo "smoke training failed"; tr '\r' '\n' < runs/modal_m_smoke.log | grep -i -E "Error|Traceback|refus" | tail -8; exit 1; }
tr '\r' '\n' < runs/modal_m_smoke.log | grep -E "'loss'|train_runtime|merged files|merging" | cut -c1-260 | tail -9
(cd train && $M run --detach modal_generate.py --family mistral --limit 8 --seeds 0 --data data/eval_all.jsonl --out evals/m-smoke \
  --models "mbase=mistralai/Ministral-3-14B-Instruct-2512-BF16,msmoke=/mnt/halo/checkpoints/m-smoke/merged") > runs/modal_eval_m_smoke.log 2>&1 \
  || { echo "smoke sampling failed"; tr '\r' '\n' < runs/modal_eval_m_smoke.log | grep -i -E "Error|Traceback" | tail -8; exit 1; }
for name in mbase msmoke; do
  dir="runs/m-smoke/$name"; mkdir -p "$dir"
  $M volume get --force halo-rtl "/evals/m-smoke/$name/seed0/completions.jsonl" "$dir/completions.jsonl" > /dev/null 2>&1
  python3 -m rtlbench.baseline --data data/eval_all.jsonl --limit 8 --model "$name" --phase check --workers 4 --out "$dir" > "$dir/check.log" 2>&1
  python3 -c "
import json
d=json.load(open('$dir/summary.json')); print('$name', d['items'], 'items', d['status_counts'], 'tokens', d['mean_completion_tokens'])"
done
tr '\r' '\n' < runs/modal_eval_m_smoke.log | grep -E "generated in" | cut -c1-100
