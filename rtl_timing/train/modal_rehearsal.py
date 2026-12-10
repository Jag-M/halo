"""Rehearsal of a rerun from a clean checkout: a fresh clone of the submission branch replaces /workspace in
the public Halo training image (as `whitehalo launch` mounts a checkout), and the submission's own commands
run there on one B200: the eval on the released weights, a six-step training smoke test with the merge, and
the eval on what that produced.

  REHEARSAL_CHECKOUT=/path/to/fresh/clone modal run --detach train/modal_rehearsal.py

The released weights and a copy of the training set are read from the Modal volume, since neither is on the
Hub yet; the base model comes from the Hub.
"""
import os
import subprocess

import modal

app = modal.App("halo-rtl-rehearsal")
volume = modal.Volume.from_name("halo-rtl", create_if_missing=True, version=2)
checkout = os.environ.get("REHEARSAL_CHECKOUT", "/nonexistent")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .run_commands("rm -rf /workspace && mkdir /workspace")
    .add_local_dir(checkout, "/workspace", copy=True, ignore=[".git"])
)


@app.function(image=image, gpu="B200", cpu=16, memory=65536, volumes={"/mnt/halo": volume}, timeout=40 * 60)
def rehearse(weights: str, train_data: str) -> None:
    def sh(cmd: str, **env) -> int:
        print(f"\n$ {cmd}", flush=True)
        code = subprocess.call(["bash", "-o", "pipefail", "-c", cmd], cwd="/workspace", env={**os.environ, **env})
        print(f"[exit {code}]", flush=True)
        return code
    sh("ls rtl_timing; test ! -e rtl_timing/tools && echo 'no tools in the checkout'")
    if sh(f"bash rtl_timing/eval.sh {weights} 0 | tail -1", RTLBENCH_LIMIT="24"):
        return
    if sh("bash rtl_timing/train.sh /tmp/rehearsal-train 2>&1 | grep -E \"'loss'|train_runtime|merged model|score it|Error|Traceback|refus\" | cut -c1-200 | tail -12",
          RTLBENCH_TRAIN_DATA=train_data, RTLBENCH_TRAIN_EXTRA="--max_steps=6 --save_strategy=steps --save_steps=6"):
        return
    sh("ls /tmp/rehearsal-train /tmp/rehearsal-train/merged | head -30")
    sh("bash rtl_timing/eval.sh /tmp/rehearsal-train/merged 0 | tail -1", RTLBENCH_LIMIT="8")


@app.local_entrypoint()
def main(weights: str = "/mnt/halo/checkpoints/m4/merged", train_data: str = "/mnt/halo/rounds/m4/sft_written.jsonl") -> None:
    rehearse.remote(weights, train_data)
