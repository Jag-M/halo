"""Modal entry points for the training loop. DRAFT: written from Halo's docs, not yet run.

  modal run train/modal_app.py::smoke                       # ~10 optimizer steps, nothing saved
  modal run train/modal_app.py::rollout --round-id r0       # sample + prove + reward, on one B200
  modal run train/modal_app.py::train --round-id r0         # offline GRPO on that round's groups
  modal run train/modal_app.py::evaluate --checkpoint r0    # eval set, 3 seeds

One round = rollout (policy = last checkpoint, or the base model for r0) then train.
State lives on the Modal volume `halo-rtl`: rounds/<id>/, checkpoints/<id>/, archive.json.
"""
from __future__ import annotations

import subprocess
import time
import urllib.request
from pathlib import Path

import modal

app = modal.App("halo-rtl-timing")
vol = modal.Volume.from_name("halo-rtl", create_if_missing=True, version=2)
ROOT = Path(__file__).resolve().parent.parent
ENV = {"PYTHONPATH": "/workspace:/opt/rtl", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp",
       "HALO_DATA_ROOT": "/mnt/halo", "RTLBENCH_TOOLS": "/opt/rtl/tools",
       "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def with_bench(image: modal.Image) -> modal.Image:
    """Add the benchmark code and the prebuilt EDA tools to an image."""
    return (image.apt_install("curl", "ca-certificates")
            .add_local_dir(str(ROOT / "rtlbench"), "/opt/rtl/rtlbench", copy=True)
            .add_local_dir(str(ROOT / "train"), "/opt/rtl/train", copy=True)
            .add_local_file(str(ROOT / "setup.sh"), "/opt/rtl/setup.sh", copy=True)
            .run_commands("cd /opt/rtl && bash setup.sh")
            .env(ENV))


train_image = with_bench(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"))
serve_image = with_bench(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0").entrypoint([]))
hf = modal.Secret.from_name("huggingface-secret")
COMMON = dict(volumes={"/mnt/halo": vol}, secrets=[hf], timeout=6 * 3600)


def _config(name: str, round_id: str) -> str:
    text = Path(f"/opt/rtl/train/configs/{name}").read_text().replace("ROUND", round_id)
    out = Path(f"/mnt/halo/rounds/{round_id}/{name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return str(out)


@app.function(image=train_image, gpu="B200", **COMMON)
def smoke(round_id: str = "smoke") -> int:
    """Ten optimizer steps on a slice, nothing saved: does one GPU hold the model, and how fast is a step?"""
    cfg = _config("gptoss20b_offline_grpo_lora.yaml", round_id)
    return subprocess.call(["halo", "launch", "grpo/offline", cfg, "-n", "1", "--max_steps=10",
                            "--save_strategy=no"], cwd="/workspace")


@app.function(image=train_image, gpu="B200", **COMMON)
def train(round_id: str, method: str = "grpo") -> int:
    name = "gptoss20b_offline_grpo_lora.yaml" if method == "grpo" else "gptoss20b_sft_wins_lora.yaml"
    launch = "grpo/offline" if method == "grpo" else "sft"
    rc = subprocess.call(["halo", "launch", launch, _config(name, round_id), "-n", "1"], cwd="/workspace")
    vol.commit()
    return rc


@app.function(image=serve_image, gpu="B200", cpu=32, memory=65536, **COMMON)
def rollout(round_id: str, model: str = "unsloth/gpt-oss-20b-BF16", tasks: str = "train.jsonl",
            samples: int = 8, limit: int = 0) -> None:
    """Serve the current policy with vLLM and run rtlbench.rollout against it; proofs run on this box's CPUs."""
    server = subprocess.Popen(["vllm", "serve", model, "--served-model-name", "policy", "--port", "8000",
                               "--max-model-len", "16384"])
    for _ in range(360):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
            break
        except Exception:
            time.sleep(5)
    cmd = ["python3", "-m", "rtlbench.rollout", "--tasks", f"/mnt/halo/data/{tasks}",
           "--out", f"/mnt/halo/rounds/{round_id}", "--archive", "/mnt/halo/archive.json",
           "--model", "policy", "--base-url", "http://127.0.0.1:8000/v1", "--samples", str(samples),
           "--parallel", "128", "--task-parallel", "24", "--workers", "28", "--source", round_id]
    if limit:
        cmd += ["--limit", str(limit)]
    subprocess.check_call(cmd, cwd="/opt/rtl")
    server.terminate()
    vol.commit()


@app.function(image=serve_image, gpu="B200", cpu=32, memory=65536, **COMMON)
def evaluate(checkpoint: str = "", seeds: int = 3, data: str = "eval_all.jsonl") -> None:
    """Score the base model or a checkpoint on the eval set, once per seed."""
    model = f"/mnt/halo/checkpoints/{checkpoint}" if checkpoint else "unsloth/gpt-oss-20b-BF16"
    server = subprocess.Popen(["vllm", "serve", model, "--served-model-name", "policy", "--port", "8000",
                               "--max-model-len", "16384"])
    for _ in range(360):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
            break
        except Exception:
            time.sleep(5)
    for seed in range(seeds):
        subprocess.check_call(["python3", "-m", "rtlbench.baseline", "--data", f"/mnt/halo/data/{data}",
                               "--model", "policy", "--base-url", "http://127.0.0.1:8000/v1", "--seed", str(seed),
                               "--temperature", "0.7", "--max-tokens", "12000", "--parallel", "64", "--workers", "28",
                               "--out", f"/mnt/halo/evals/{checkpoint or 'base'}/seed{seed}"], cwd="/opt/rtl")
    server.terminate()
    vol.commit()
