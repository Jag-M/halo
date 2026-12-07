#!/usr/bin/env bash
# Second half of the Ministral smoke test at a chosen temperature: serve the base and the six-step merged
# model, sample 8 eval items from each, proof-check here.   mistral_smoke_sample.sh 0.05
set -uo pipefail
cd "$(dirname "$0")/.."
T=${1:-0.05}; OUT="m-smoke-t$T"
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
(cd train && $M run --detach modal_generate.py --family mistral --temperature "$T" --limit 8 --seeds 0 --data data/eval_all.jsonl --out "evals/$OUT" \
  --models "mbase=mistralai/Ministral-3-14B-Instruct-2512-BF16,msmoke=/mnt/halo/checkpoints/m-smoke/merged") > "runs/modal_eval_$OUT.log" 2>&1 \
  || { echo "smoke sampling failed"; tr '\r' '\n' < "runs/modal_eval_$OUT.log" | grep -i -E "Error|Traceback" | tail -8; exit 1; }
for name in mbase msmoke; do
  dir="runs/$OUT/$name"; mkdir -p "$dir"
  $M volume get --force halo-rtl "/evals/$OUT/$name/seed0/completions.jsonl" "$dir/completions.jsonl" > /dev/null 2>&1
  python3 -m rtlbench.baseline --data data/eval_all.jsonl --limit 8 --model "$name" --phase check --workers 4 --out "$dir" > "$dir/check.log" 2>&1
  python3 -c "
import json
d=json.load(open('$dir/summary.json')); print('$name', d['items'], 'items', d['status_counts'], 'tokens', d['mean_completion_tokens'])
print('   finish:', [json.loads(l)['finish'] for l in open('$dir/completions.jsonl')])"
done
