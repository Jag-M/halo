#!/usr/bin/env bash
# Local CPU baseline with llama-cpp-python. usage: local_qwen.sh DATA OUT [extra baseline args]
set -uo pipefail
cd "$(dirname "$0")/.."
DATA=$1; OUT=$2; shift 2
tools/llm-venv/bin/python -m llama_cpp.server --model tools/models/Qwen3-4B-Q4_K_M.gguf --n_ctx 8192 --n_threads 4 --host 127.0.0.1 --port 8080 > /tmp/b7bf-halo/llama.log 2>&1 &
SRV=$!
until curl -s http://127.0.0.1:8080/v1/models >/dev/null 2>&1; do sleep 2; done
python3 -m rtlbench.baseline --data "$DATA" --model qwen3-4b-q4 --base-url http://127.0.0.1:8080/v1 --phase generate --out "$OUT" "$@" > "$OUT.gen.log" 2>&1
kill $SRV; wait $SRV 2>/dev/null
python3 -m rtlbench.baseline --data "$DATA" --model qwen3-4b-q4 --phase check --out "$OUT" | python3 -I -c "
import json,sys
d=json.load(sys.stdin); print({k:d[k] for k in ('items','compiles','proven_equivalent','faster_and_equivalent','mean_reward','status_counts','mean_completion_tokens')})"
