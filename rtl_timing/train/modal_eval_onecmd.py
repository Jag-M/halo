"""Rehearsal of the judges' rerun: `bash eval.sh MODEL SEED` inside the public Halo training image on one
B200, with this checkout mounted as a clean copy (code and the eval file only, no tools, no caches of ours
except the model weights already on the volume).

  modal run --detach train/modal_eval_onecmd.py --model /mnt/halo/checkpoints/m3/merged --seeds 0 [--limit 16]
"""
import subprocess

import modal

app = modal.App("halo-rtl-eval-onecmd")
volume = modal.Volume.from_name("halo-rtl", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_dir("../rtlbench", "/workspace/rtl_timing/rtlbench", copy=True)
    .add_local_file("../setup.sh", "/workspace/rtl_timing/setup.sh", copy=True)
    .add_local_file("../eval.sh", "/workspace/rtl_timing/eval.sh", copy=True)
    .add_local_file("../data/eval_all.jsonl", "/workspace/rtl_timing/data/eval_all.jsonl", copy=True)
    .add_local_file("../data/dev.jsonl", "/workspace/rtl_timing/data/dev.jsonl", copy=True)
)


@app.function(image=image, gpu="B200", cpu=16, memory=65536, volumes={"/mnt/halo": volume}, timeout=50 * 60)
def run(model: str, seeds: str = "0", limit: int = 0, data: str = "", out: str = "") -> None:
    import os
    import shutil
    env = dict(os.environ)
    if limit:
        env["RTLBENCH_LIMIT"] = str(limit)
    if data:
        env["RTLBENCH_DATA"] = data
    for seed in seeds.split(","):
        code = subprocess.call(["bash", "rtl_timing/eval.sh", model, seed], cwd="/workspace", env=env)
        print(f"eval.sh exit code {code} for seed {seed}", flush=True)
    if out:      # keep the answers and scores for this rehearsal
        shutil.copytree(os.path.expanduser("~/.cache/rtlbench/runs"), f"/mnt/halo/{out}", dirs_exist_ok=True)
        volume.commit()


@app.local_entrypoint()
def main(model: str, seeds: str = "0", limit: int = 0, data: str = "", out: str = "") -> None:
    run.remote(model, seeds, limit, data, out)
