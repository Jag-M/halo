#!/usr/bin/env bash
# Train one run on Modal, sample its checkpoint on the eval set, proof-check here, print the summary.
#   train_and_eval.sh NAME CONFIG METHOD      e.g.  train_and_eval.sh r3 configs/r3_sft_wins.yaml sft
set -uo pipefail
cd "$(dirname "$0")/../train"
NAME=$1; CONFIG=$2; METHOD=$3
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
$M run --detach modal_train.py --config "$CONFIG" --method "$METHOD" --full > "../runs/modal_$NAME.log" 2>&1 || { echo "training failed"; tr '\r' '\n' < "../runs/modal_$NAME.log" | grep -i -E "Error|Traceback" | tail -5; exit 1; }
CKPT=$($M volume ls halo-rtl "/checkpoints/$NAME" 2>/dev/null | grep -o "checkpoints/$NAME/checkpoint-[0-9]*" | sort -t- -k2 -n | tail -1)
[ -n "$CKPT" ] || { echo "no checkpoint found"; exit 1; }
echo "trained: $CKPT"
$M run --detach modal_generate.py --models "$NAME=/mnt/halo/$CKPT" --data data/eval_all.jsonl --out "evals/$NAME" --seeds 0 > "../runs/modal_eval_$NAME.log" 2>&1 || { echo "sampling failed"; tr '\r' '\n' < "../runs/modal_eval_$NAME.log" | grep -i -E "Error|Traceback" | tail -5; exit 1; }
cd ..
mkdir -p "runs/eval-modal-$NAME/$NAME"
$M volume get --force halo-rtl "/evals/$NAME/$NAME/seed0/completions.jsonl" "runs/eval-modal-$NAME/$NAME/completions.jsonl" > /dev/null 2>&1
python3 -m rtlbench.baseline --data data/eval_all.jsonl --model "$NAME" --phase check --workers 4 --out "runs/eval-modal-$NAME/$NAME" > "runs/eval-modal-$NAME.check.log" 2>&1
python3 - "$NAME" <<'PY'
import json, sys
name = sys.argv[1]
runs = {"base": "runs/eval-modal-r1/base/summary.json", name: f"runs/eval-modal-{name}/{name}/summary.json"}
data = {k: json.load(open(v)) for k, v in runs.items()}
for k, d in data.items():
    print(k, {x: (round(d[x], 4) if isinstance(d[x], float) else d[x]) for x in
              ("faster_and_equivalent", "mean_reward", "proven_equivalent", "compiles", "status_counts", "mean_completion_tokens")})
print("family          n  base  " + name)
for f in sorted(data["base"]["by_family"]):
    b, r = data["base"]["by_family"][f], data[name]["by_family"][f]
    print(f"{f:14} {b['n']:3}  {b['faster']:.2f}  {r['faster']:.2f}")
PY
