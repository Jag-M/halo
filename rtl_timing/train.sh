#!/usr/bin/env bash
# Retrain the released model with Halo, then fold the LoRA adapter into the base weights so it can be scored.
#
#   bash train.sh [OUTPUT_DIR]        one B200, about 33 minutes; then: bash eval.sh OUTPUT_DIR/merged 0
#
# Run it from the Halo checkout that holds this folder, in the Halo training image. Nothing is written inside
# the repository: the output goes under $RTLBENCH_HOME (default ~/.cache/rtlbench) unless OUTPUT_DIR is given.
# RTLBENCH_TRAIN_DATA=<file.jsonl> trains from a local copy of the training set instead of the Hub dataset.
# RTLBENCH_TRAIN_EXTRA="--max_steps=6 ..." passes extra options to the trainer (a smoke test).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-${RTLBENCH_HOME:-$HOME/.cache/rtlbench}/train/ministral3-14b-rtl-timing}
CONFIG="$HERE/train/ministral3-14b-rtl-timing-lora.yaml"
mkdir -p "$OUT"
if [ -n "${RTLBENCH_TRAIN_DATA:-}" ]; then
  # beside the output folder, not in it: Halo refuses to start in a folder that is not empty
  sed "s#^- .*rtl-timing-bench.*#- $RTLBENCH_TRAIN_DATA#" "$CONFIG" > "${OUT%/}.config.yaml"
  CONFIG="${OUT%/}.config.yaml"
fi
cd "$HERE/.."
# shellcheck disable=SC2086
halo launch sft "$CONFIG" -n 1 -- --report_to=none --output_dir="$OUT" ${RTLBENCH_TRAIN_EXTRA:-}
ADAPTER=$(ls -d "$OUT"/checkpoint-* | awk -F'checkpoint-' '{print $NF, $0}' | sort -n | tail -1 | cut -d' ' -f2-)
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$ADAPTER" --output_dir "$OUT/merged"
echo "merged model: $OUT/merged"
echo "score it with: bash $HERE/eval.sh $OUT/merged 0"
