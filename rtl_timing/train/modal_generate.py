"""Sample a model on a task file with vLLM on one Modal B200; proofs are checked elsewhere, on CPU.

  modal run --detach train/modal_generate.py --models "base=unsloth/gpt-oss-20b-BF16,r1=/mnt/halo/checkpoints/r1/checkpoint-421" \
      --data data/eval_all.jsonl --out evals/r1 --seeds 0

For each model it serves the checkpoint, writes rtlbench completions under /mnt/halo/<out>/<name>/seed<k>/,
then stops the server. Fetch them with `modal volume get` and score with `rtlbench.baseline --phase check`.
"""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.request

import modal

MINUTES = 60
app = modal.App("halo-rtl-generate")
volume = modal.Volume.from_name("halo-rtl", create_if_missing=True, version=2)
image = (
    # The image has no `python` Modal recognizes, so Modal adds one for this file; `vllm` keeps its own interpreter.
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/opt/rtl", "VLLM_USE_V2_MODEL_RUNNER": "1"})
    .add_local_dir("../rtlbench", "/opt/rtl/rtlbench", copy=True)
)


# How each family is served. Ministral 3 goes through vLLM's HF route for the Hub release and for a merged export
# alike, with the window at the tower's 16,384-token scale start (Halo's rollout-server notes).
SERVE_FLAGS = {
    "gptoss": ["--moe-backend", "triton", "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
               "--reasoning-parser", "openai_gptoss"],
    "mistral": ["--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf"],
}


def _serve(model: str, family: str = "gptoss") -> subprocess.Popen:
    server = subprocess.Popen([
        "vllm", "serve", model, "--served-model-name", "policy", "--port", "8000", "--dtype", "auto",
        "--gpu-memory-utilization", "0.90", "--max-model-len", "16384", *SERVE_FLAGS[family],
    ])
    for _ in range(180):
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {server.returncode} while loading {model}")
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3)
            return server
        except OSError:
            time.sleep(5)
    server.terminate()
    raise RuntimeError(f"vLLM did not become healthy for {model}")


@app.function(image=image, gpu="B200", cpu=8, volumes={"/mnt/halo": volume}, timeout=45 * MINUTES)
def generate(models: str, data: str, out: str, seeds: str = "0", limit: int = 0, max_tokens: int = 12000,
             temperature: float = 1.0, parallel: int = 128, modes: str = "blind", family: str = "gptoss",
             temperatures: str = "") -> None:
    # `temperatures` (comma-separated) samples the same file at several temperatures with one model load;
    # each lands under <name>/t<temperature>/seed<k>.
    temps = [float(t) for t in temperatures.split(",")] if temperatures else [temperature]
    for spec in models.split(","):
        name, path = spec.split("=", 1)
        server = _serve(path, family)
        try:
            for temperature, mode, seed in [(t, m, s) for t in temps for m in modes.split(",") for s in seeds.split(",")]:
                sub = f"{name}/seed{seed}" if modes == "blind" else f"{name}/{mode}/seed{seed}"
                if temperatures:
                    sub = f"{name}/t{temperature:g}/seed{seed}"
                cmd = [sys.executable, "-m", "rtlbench.baseline", "--phase", "generate", "--data", f"/mnt/halo/{data}",
                       "--out", f"/mnt/halo/{out}/{sub}", "--model", "policy",
                       "--base-url", "http://127.0.0.1:8000/v1", "--seed", seed, "--temperature", str(temperature),
                       "--max-tokens", str(max_tokens), "--parallel", str(parallel)]
                if limit:
                    cmd += ["--limit", str(limit)]
                if mode == "report":
                    cmd += ["--with-report"]
                started = time.time()
                subprocess.check_call(cmd, cwd="/opt/rtl")
                print(f"{name} {mode} seed {seed}: generated in {time.time() - started:.0f}s", flush=True)
                volume.commit()
        finally:
            server.terminate()
            server.wait(timeout=120)


@app.local_entrypoint()
def main(models: str, data: str, out: str, seeds: str = "0", limit: int = 0, modes: str = "blind",
         family: str = "gptoss", temperature: float = 1.0, temperatures: str = "") -> None:
    generate.remote(models, data, out, seeds, limit, temperature=temperature, modes=modes, family=family,
                    temperatures=temperatures)
