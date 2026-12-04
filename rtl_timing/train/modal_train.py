"""Run a Halo training job (offline GRPO by default, `--method sft` for SFT) on one Modal B200. Config and data live on the Modal volume `halo-rtl`.

  modal volume put halo-rtl <config.yaml> /configs/<config.yaml>
  modal volume put halo-rtl <offline_grpo.jsonl> /rounds/<round>/offline_grpo.jsonl
  modal run --detach train/modal_train.py --config configs/<config.yaml> [--extra "--max_steps=6 ..."]

The function's timeout is the spending cap: a B200 is billed per second while it runs.
"""
from __future__ import annotations

import shlex
import subprocess

import modal

MINUTES = 60
app = modal.App("halo-rtl-train")
volume = modal.Volume.from_name("halo-rtl", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
    })
)


@app.function(image=image, gpu="B200", volumes={"/mnt/halo": volume}, timeout=30 * MINUTES)
def smoke(config: str, extra: str = "", method: str = "grpo/offline") -> int:
    return _launch(config, extra, method)


@app.function(image=image, gpu="B200", volumes={"/mnt/halo": volume}, timeout=60 * MINUTES)
def train(config: str, extra: str = "", method: str = "grpo/offline") -> int:
    return _launch(config, extra, method)


def _launch(config: str, extra: str, method: str) -> int:
    for sub in ("hf/datasets", "tmp", "checkpoints"):
        subprocess.run(["mkdir", "-p", f"/mnt/halo/{sub}"], check=True)
    cmd = ["halo", "launch", method, f"/mnt/halo/{config}", "-n", "1", "--", "--report_to=none",
           *shlex.split(extra)]
    code = subprocess.call(cmd, cwd="/workspace")
    volume.commit()
    return code


@app.local_entrypoint()
def main(config: str, extra: str = "", full: bool = False, method: str = "grpo/offline") -> None:
    code = (train if full else smoke).remote(config, extra, method)
    if code != 0:
        raise SystemExit(code)
