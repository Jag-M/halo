"""Probe of the public Halo training image, on CPU: what it holds for serving a model, and whether the
checker's tools install and run there (the judges rerun the eval from a clean checkout on this image)."""
import subprocess
import modal

app = modal.App("halo-rtl-probe")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .add_local_dir("../rtlbench", "/opt/rtl/rtlbench", copy=True)
    .add_local_dir("../tests", "/opt/rtl/tests", copy=True)
    .add_local_file("../setup.sh", "/opt/rtl/setup.sh", copy=True)
    .add_local_file("../data/eval_smoke.jsonl", "/opt/rtl/data/eval_smoke.jsonl", copy=True)
    .add_local_file("../data/eval_seq_smoke.jsonl", "/opt/rtl/data/eval_seq_smoke.jsonl", copy=True)
)


@app.function(image=image, cpu=8, memory=16384, timeout=20 * 60)
def probe() -> None:
    def sh(cmd: str) -> None:
        print(f"$ {cmd}", flush=True)
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd="/opt/rtl")
        print((p.stdout + p.stderr)[-1800:], f"[exit {p.returncode}]", flush=True)
    sh("which python python3 vllm sglang halo whitehalo curl tar xz; python --version; nproc; cat /etc/os-release | head -2; ldd --version | head -1")
    sh("python -c \"import vllm; print('vllm', vllm.__version__)\"")
    sh("python -c \"import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)\"")
    sh("pip list 2>/dev/null | grep -i -E '^(vllm|sglang|transformers|torch|flash|peft|accelerate|pytest|mistral)' ")
    sh("ls /workspace | head -30; ls /workspace/scripts/inference 2>/dev/null | head -20")
    sh("time (RTLBENCH_TOOLS=/tmp/rtl-tools bash setup.sh 2>&1 | tail -3)")
    sh("time (RTLBENCH_TOOLS=/tmp/rtl-tools python -m rtlbench.baseline --data data/eval_smoke.jsonl --use-ref --workers 8 --out /tmp/ref-comb 2>&1 | grep -E 'faster_and_equivalent|status_counts|items')")
    sh("time (RTLBENCH_TOOLS=/tmp/rtl-tools python -m rtlbench.baseline --data data/eval_seq_smoke.jsonl --use-ref --workers 8 --out /tmp/ref-seq 2>&1 | grep -E 'faster_and_equivalent|status_counts|items')")
    sh("RTLBENCH_TOOLS=/tmp/rtl-tools python -m pytest -q tests 2>&1 | tail -2")


@app.local_entrypoint()
def main() -> None:
    probe.remote()
