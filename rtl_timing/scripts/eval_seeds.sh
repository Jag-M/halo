#!/usr/bin/env bash
# Sample models on the eval set for extra seeds on Modal, proof-check here, print per-seed results.
#   eval_seeds.sh OUT "name=path,name=path" "1,2"
set -uo pipefail
cd "$(dirname "$0")/../train"
OUT=$1; MODELS=$2; SEEDS=$3
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
$M run --detach modal_generate.py --models "$MODELS" --data data/eval_all.jsonl --out "evals/$OUT" --seeds "$SEEDS" > "../runs/modal_eval_$OUT.log" 2>&1 || { echo "sampling failed"; tr '\r' '\n' < "../runs/modal_eval_$OUT.log" | grep -i -E "Error|Traceback" | tail -5; exit 1; }
cd ..
for spec in ${MODELS//,/ }; do
  name=${spec%%=*}
  for seed in ${SEEDS//,/ }; do
    dir="runs/eval-modal-$OUT/$name/seed$seed"
    mkdir -p "$dir"
    $M volume get --force halo-rtl "/evals/$OUT/$name/seed$seed/completions.jsonl" "$dir/completions.jsonl" > /dev/null 2>&1
    python3 -m rtlbench.baseline --data data/eval_all.jsonl --model "$name" --phase check --workers 4 --out "$dir" > "$dir/check.log" 2>&1
    python3 -c "
import json,sys
d=json.load(open('$dir/summary.json'))
print('$name seed $seed', round(d['faster_and_equivalent'],4), round(d['mean_reward'],4), d['mean_completion_tokens'], d['status_counts'])"
  done
done
