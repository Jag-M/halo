#!/usr/bin/env bash
# One command that scores a model on the timing benchmark: the share of the 279 eval items for which its
# rewrite is proven equivalent to the original and has a critical path at least 2% shorter after synthesis
# (the longest input-to-output path of a combinational module, the longest register-bounded path of a clocked one).
#
#   bash eval.sh MODEL [SEED]        MODEL is a Hub id or a local path of a transformers checkpoint
#   bash eval.sh mistralai/Ministral-3-14B-Instruct-2512-BF16 0
#
# It needs one GPU and the Halo training image (torch and transformers), no token and no server. It downloads
# the prebuilt proof and synthesis tools (Yosys, ABC, rIC3, the Sky130 library) on first use, samples one
# answer per item at temperature 0.05, proof-checks every answer on the CPUs, and prints the score.
# Nothing is written inside the repository: tools and results go under $RTLBENCH_HOME (default ~/.cache/rtlbench).
# Other task files: RTLBENCH_DATA=data/dev.jsonl bash eval.sh MODEL
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL=${1:?usage: bash eval.sh MODEL [SEED]}
SEED=${2:-0}
HOME_DIR=${RTLBENCH_HOME:-$HOME/.cache/rtlbench}
export RTLBENCH_TOOLS=${RTLBENCH_TOOLS:-$HOME_DIR/tools}
DATA=${RTLBENCH_DATA:-$HERE/data/eval_all.jsonl}
[ -f "$DATA" ] || DATA="$HERE/$DATA"
OUT="$HOME_DIR/runs/$(basename "$DATA" .jsonl)/$(echo "$MODEL" | tr '/:' '__')/seed$SEED"
mkdir -p "$RTLBENCH_TOOLS" "$OUT"
bash "$HERE/setup.sh" >&2
cd "$HERE"
python -m rtlbench.local_generate --data "$DATA" --model "$MODEL" --seed "$SEED" --out "$OUT" \
  --temperature "${RTLBENCH_TEMPERATURE:-0.05}" --batch "${RTLBENCH_BATCH:-96}" ${RTLBENCH_LIMIT:+--limit "$RTLBENCH_LIMIT"} >&2
python -m rtlbench.baseline --data "$DATA" --model "$MODEL" --phase check --workers "$(nproc)" --out "$OUT" \
  ${RTLBENCH_LIMIT:+--limit "$RTLBENCH_LIMIT"} > "$OUT/check.log" 2>&1 || { tail -5 "$OUT/check.log" >&2; exit 1; }
python - "$OUT/summary.json" "$MODEL" "$SEED" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
n = d["items"]
print(json.dumps({"model": sys.argv[2], "seed": int(sys.argv[3]), "items": n,
                  "proven_equivalent_and_faster": round(d["faster_and_equivalent"], 4),
                  "proven_equivalent": round(d["proven_equivalent"], 4), "mean_reward": round(d["mean_reward"], 4),
                  "mean_completion_tokens": d["mean_completion_tokens"], "status_counts": d["status_counts"],
                  "by_family": {f: v["faster"] for f, v in d["by_family"].items()}}))
print(f"score: {d['faster_and_equivalent']:.4f} ({round(d['faster_and_equivalent'] * n)} of {n} items proven equivalent and faster)")
PY
