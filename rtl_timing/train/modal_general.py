"""Sample models on the general-ability questions (rtlbench.general) with vLLM on one Modal B200.

  modal run --detach train/modal_general.py --models "base=unsloth/gpt-oss-20b-BF16,r5=/mnt/halo/checkpoints/r5/checkpoint-498" \
      --data data/general.jsonl --out evals/general --seeds 0,1,2

Same serving setup as modal_generate.py. Answers land under /mnt/halo/<out>/<name>/seed<k>/ and are scored on CPU
with `python -m rtlbench.general --phase score`.
"""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.request

import modal

MINUTES = 60
app = modal.App("halo-rtl-general")
volume = modal.Volume.from_name("halo-rtl", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/opt/rtl", "VLLM_USE_V2_MODEL_RUNNER": "1"})
    .add_local_dir("../rtlbench", "/opt/rtl/rtlbench", copy=True)
)


SERVE_FLAGS = {      # as in modal_generate.py
    "gptoss": ["--moe-backend", "triton", "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
               "--reasoning-parser", "openai_gptoss"],
    "mistral": ["--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf"],
}


TOOL_FLAGS = {"mistral": ["--enable-auto-tool-choice", "--tool-call-parser", "mistral"],
              "gptoss": ["--enable-auto-tool-choice", "--tool-call-parser", "openai"]}


def _serve(model: str, family: str = "gptoss", tools: bool = False) -> subprocess.Popen:
    server = subprocess.Popen([
        "vllm", "serve", model, "--served-model-name", "policy", "--port", "8000", "--dtype", "auto",
        "--gpu-memory-utilization", "0.90", "--max-model-len", "16384", *SERVE_FLAGS[family],
        *(TOOL_FLAGS[family] if tools else []),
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


@app.function(image=image, gpu="B200", cpu=8, volumes={"/mnt/halo": volume}, timeout=30 * MINUTES)
def generate(models: str, data: str, out: str, seeds: str = "0", max_tokens: int = 6000, parallel: int = 192,
             family: str = "gptoss", temperature: float = 1.0, module: str = "rtlbench.general", tools: bool = False) -> None:
    # `module` is the question set: rtlbench.general (knowledge, arithmetic, Python) or rtlbench.behaviour
    # (instruction following and tool calls, which needs `tools` so the server parses tool calls)
    for spec in models.split(","):
        name, path = spec.split("=", 1)
        server = _serve(path, family, tools)
        try:
            for seed in seeds.split(","):
                started = time.time()
                subprocess.check_call([sys.executable, "-m", module, "--phase", "generate",
                                       "--data", f"/mnt/halo/{data}", "--out", f"/mnt/halo/{out}/{name}/seed{seed}",
                                       "--seed", seed, "--max-tokens", str(max_tokens), "--parallel", str(parallel),
                                       "--temperature", str(temperature)],
                                      cwd="/opt/rtl")
                print(f"{name} seed {seed}: generated in {time.time() - started:.0f}s", flush=True)
                volume.commit()
        finally:
            server.terminate()
            server.wait(timeout=120)


@app.local_entrypoint()
def main(models: str, data: str, out: str, seeds: str = "0", family: str = "gptoss", temperature: float = 1.0,
         module: str = "rtlbench.general", tools: bool = False, max_tokens: int = 6000) -> None:
    generate.remote(models, data, out, seeds, max_tokens=max_tokens, family=family, temperature=temperature, module=module, tools=tools)
