#!/usr/bin/env bash
# Smoke test on HuggingFace Jobs: ten offline-GRPO steps of gpt-oss-20b + LoRA on one RTX PRO 6000,
# nothing saved. Answers two questions: does one GPU hold the model, and how long is a step?
# The folder train/smoke (config + a small rollout file) is uploaded to a private bucket and mounted read-only.
#   bash train/hf_smoke.sh            # submit
#   bash train/hf_smoke.sh --dry-run  # print the job spec, submit nothing
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:---detach}
hf jobs run "$mode" \
  --name rtl-timing-smoke \
  --flavor rtx-pro-6000 \
  --timeout 90m \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/tmp/hf \
  -v ./smoke:/smoke:ro \
  public.ecr.aws/whitecircle/halo:blackwell-1.3.0 -- \
  halo launch grpo/offline /smoke/gptoss20b_offline_grpo_lora.yaml -n 1 -- \
    --max_steps=10 --report_to=none
