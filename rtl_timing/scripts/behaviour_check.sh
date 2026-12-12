#!/usr/bin/env bash
# Behaviour check: instruction following and tool calls (rtlbench.behaviour), base against a tuned model,
# three seeds each on one Modal B200, scored here.
#   FAMILY=mistral TEMPERATURE=0.05 behaviour_check.sh "mbase=<hub id>,m4=/mnt/halo/checkpoints/m4/merged"
set -uo pipefail
cd "$(dirname "$0")/.."
MODELS=$1; SEEDS=${2:-0,1,2}
FAMILY=${FAMILY:-gptoss}; TEMPERATURE=${TEMPERATURE:-1.0}; OUT=${OUT:-behaviour}
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
python3 -m rtlbench.behaviour --phase build --data data/behaviour.jsonl > /dev/null
$M volume put --force halo-rtl data/behaviour.jsonl /data/behaviour.jsonl > /dev/null 2>&1 || { echo "data upload failed"; exit 1; }
(cd train && $M run --detach modal_general.py --models "$MODELS" --data data/behaviour.jsonl --out "evals/$OUT" --seeds "$SEEDS" \
  --family "$FAMILY" --temperature "$TEMPERATURE" --module rtlbench.behaviour --tools --max-tokens 1500) > "runs/modal_$OUT.log" 2>&1 \
  || { echo "sampling failed"; tr '\r' '\n' < "runs/modal_$OUT.log" | grep -i -E "Error|Traceback" | tail -6; exit 1; }
for spec in ${MODELS//,/ }; do
  name=${spec%%=*}
  for seed in ${SEEDS//,/ }; do
    dir="runs/$OUT/$name/seed$seed"; mkdir -p "$dir"
    $M volume get --force halo-rtl "/evals/$OUT/$name/seed$seed/completions.jsonl" "$dir/completions.jsonl" > /dev/null 2>&1
    python3 -m rtlbench.behaviour --phase score --data data/behaviour.jsonl --out "$dir" > "$dir/score.log" 2>&1
  done
done
python3 - "$MODELS" "$SEEDS" "$OUT" <<'PY'
import json, sys
names = [s.split("=")[0] for s in sys.argv[1].split(",")]
seeds = sys.argv[2].split(",")
S = {n: [json.load(open(f"runs/{sys.argv[3]}/{n}/seed{s}/summary.json")) for s in seeds] for n in names}
mean = lambda xs: sum(xs) / len(xs)
for n in names:
    print(n, {u: round(100 * mean([d["by_suite"][u]["correct"] for d in S[n]]), 1) for u in S[n][0]["by_suite"]},
          "| request errors", [d["errors"] for d in S[n]], "| tool calls parsed by the server", [d["parsed_tool_calls"] for d in S[n]],
          "| answers opening with Approach:", [d["approach_prefix"] for d in S[n]])
print("rule".ljust(28), "  ".join(n.rjust(7) for n in names))
for r in S[names[0]][0]["by_rule"]:
    print(r.ljust(28), "  ".join(f"{100 * mean([d['by_rule'][r]['correct'] for d in S[n]]):6.1f}%" for n in names), f"  (n={S[names[0]][0]['by_rule'][r]['n']})")
PY
