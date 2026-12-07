#!/usr/bin/env bash
# Ministral run 1: train Ministral 3 14B on data/m1/sft_written.jsonl (built by rtlbench.distill --written, see
# the config's header), fold the adapter into the base, then sample the base and the tuned model on the eval
# set at temperature 0.05 (Mistral's card asks for a temperature below 0.1), proof-check here, print both.
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=${1:-m1}; SEEDS=${2:-0}; T=0.05
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
$M volume put --force halo-rtl "train/modal/${NAME}_sft_written.yaml" "/configs/${NAME}_sft_written.yaml" > /dev/null 2>&1 || { echo "config upload failed"; exit 1; }
$M volume put --force halo-rtl "data/$NAME/sft_written.jsonl" "/rounds/$NAME/sft_written.jsonl" > /dev/null 2>&1 || { echo "data upload failed"; exit 1; }
(cd train && $M run --detach modal_train.py --config "configs/${NAME}_sft_written.yaml" --method sft --full --merge "checkpoints/$NAME") > "runs/modal_$NAME.log" 2>&1 \
  || { echo "training failed"; tr '\r' '\n' < "runs/modal_$NAME.log" | grep -i -E "Error|Traceback|refus" | tail -8; exit 1; }
tr '\r' '\n' < "runs/modal_$NAME.log" | grep -E "train_runtime|merging" | cut -c1-200 | tail -2
(cd train && $M run --detach modal_generate.py --family mistral --temperature $T --seeds "$SEEDS" --data data/eval_all.jsonl --out "evals/$NAME" \
  --models "mbase=mistralai/Ministral-3-14B-Instruct-2512-BF16,$NAME=/mnt/halo/checkpoints/$NAME/merged") > "runs/modal_eval_$NAME.log" 2>&1 \
  || { echo "sampling failed"; tr '\r' '\n' < "runs/modal_eval_$NAME.log" | grep -i -E "Error|Traceback" | tail -8; exit 1; }
for name in mbase "$NAME"; do
  for seed in ${SEEDS//,/ }; do
    dir="runs/eval-modal-$NAME/$name/seed$seed"; mkdir -p "$dir"
    $M volume get --force halo-rtl "/evals/$NAME/$name/seed$seed/completions.jsonl" "$dir/completions.jsonl" > /dev/null 2>&1
    python3 -m rtlbench.baseline --data data/eval_all.jsonl --model "$name" --phase check --workers 4 --out "$dir" > "$dir/check.log" 2>&1
  done
done
python3 - "$NAME" "$SEEDS" <<'PY'
import json, sys
name, seeds = sys.argv[1], sys.argv[2].split(",")
for seed in seeds:
    data = {k: json.load(open(f"runs/eval-modal-{name}/{k}/seed{seed}/summary.json")) for k in ("mbase", name)}
    print("seed", seed)
    for k, d in data.items():
        print(k, {x: (round(d[x], 4) if isinstance(d[x], float) else d[x]) for x in
                  ("faster_and_equivalent", "mean_reward", "proven_equivalent", "compiles", "status_counts", "mean_completion_tokens")})
    print("family          n  mbase  " + name)
    for f in sorted(data["mbase"]["by_family"]):
        b, r = data["mbase"]["by_family"][f], data[name]["by_family"][f]
        print(f"{f:14} {b['n']:3}  {b['faster']:.2f}  {r['faster']:.2f}")
PY
