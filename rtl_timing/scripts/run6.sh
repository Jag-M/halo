#!/usr/bin/env bash
# Run 6: upload the config and the training file (built by rtlbench.distill with --extra, see the config's
# header), then train and evaluate on Modal.
set -uo pipefail
cd "$(dirname "$0")/.."
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
$M volume put --force halo-rtl train/modal/r6_sft_distill.yaml /configs/r6_sft_distill.yaml > /dev/null 2>&1 || { echo "config upload failed"; exit 1; }
$M volume put --force halo-rtl data/r6/sft_distill.jsonl /rounds/r6/sft_distill.jsonl > /dev/null 2>&1 || { echo "data upload failed"; exit 1; }
bash scripts/train_and_eval.sh r6 configs/r6_sft_distill.yaml sft
