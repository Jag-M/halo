"""Retrain rehearsal: the released recipe, run end to end from a clean checkout in the public Halo training
image on one B200, exactly as `bash rtl_timing/train.sh` documents it (Halo's trainer, then the adapter merge).

  REHEARSAL_CHECKOUT=/path/to/fresh/clone modal run --detach train/modal_retrain.py --out checkpoints/m4-retrain

The training set is read from a copy on the Modal volume (the same rows as the Hub dataset's `train` config).
"""
import os
import subprocess

import modal

app = modal.App("halo-rtl-retrain")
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


@app.function(image=image, gpu="B200", cpu=8, memory=65536, volumes={"/mnt/halo": volume}, timeout=75 * 60)
def retrain(out: str, train_data: str) -> int:
    target = f"/mnt/halo/{out}"
    if os.path.exists(target) and os.listdir(target):
        print(f"{target} is not empty; choose a new output folder", flush=True)
        return 2
    code = subprocess.call(["bash", "-o", "pipefail", "-c",
                            f"bash rtl_timing/train.sh {target} 2>&1 | grep -E \"train_runtime|merged model|score it|Error|Traceback|refus|checkpoint-\" | cut -c1-240 | tail -12"],
                           cwd="/workspace", env={**os.environ, "RTLBENCH_TRAIN_DATA": train_data})
    print(f"train.sh exit code {code}", flush=True)
    volume.commit()
    return code


@app.local_entrypoint()
def main(out: str = "checkpoints/m4-retrain", train_data: str = "/mnt/halo/rounds/m4/sft_written.jsonl") -> None:
    code = retrain.remote(out, train_data)
    if code != 0:
        raise SystemExit(code)
