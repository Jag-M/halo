#!/usr/bin/env bash
# General-ability check: base and a tuned checkpoint on 564 public questions that have nothing to do with
# Verilog (rtlbench.general), three seeds each on one Modal B200, scored here.
#   general_check.sh "base=unsloth/gpt-oss-20b-BF16,r5=/mnt/halo/checkpoints/r5/checkpoint-498" "0,1,2"
#   FAMILY=mistral TEMPERATURE=0.05 OUT=general-m general_check.sh "mbase=mistralai/Ministral-3-14B-Instruct-2512-BF16,m1=/mnt/halo/checkpoints/m1/merged"
set -uo pipefail
cd "$(dirname "$0")/.."
MODELS=$1; SEEDS=${2:-0,1,2}
FAMILY=${FAMILY:-gptoss}; TEMPERATURE=${TEMPERATURE:-1.0}; OUT=${OUT:-general}
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
[ -f data/general.jsonl ] || python3 -m rtlbench.general --phase build --data data/general.jsonl
$M volume put --force halo-rtl data/general.jsonl /data/general.jsonl > /dev/null 2>&1 || { echo "data upload failed"; exit 1; }
(cd train && $M run --detach modal_general.py --models "$MODELS" --data data/general.jsonl --out "evals/$OUT" --seeds "$SEEDS" --family "$FAMILY" --temperature "$TEMPERATURE") > "runs/modal_$OUT.log" 2>&1 || { echo "sampling failed"; tr '\r' '\n' < "runs/modal_$OUT.log" | grep -i -E "Error|Traceback" | tail -5; exit 1; }
for spec in ${MODELS//,/ }; do
  name=${spec%%=*}
  for seed in ${SEEDS//,/ }; do
    dir="runs/$OUT/$name/seed$seed"
    mkdir -p "$dir"
    $M volume get --force halo-rtl "/evals/$OUT/$name/seed$seed/completions.jsonl" "$dir/completions.jsonl" > /dev/null 2>&1
    flock runs/.check.lock python3 -m rtlbench.general --phase score --data data/general.jsonl --out "$dir" > "$dir/score.log" 2>&1
  done
done
python3 - "$MODELS" "$SEEDS" "$OUT" <<'PY'
import json, sys
names = [s.split("=")[0] for s in sys.argv[1].split(",")]
seeds = sys.argv[2].split(",")
for name in names:
    S = [json.load(open(f"runs/{sys.argv[3]}/{name}/seed{s}/summary.json")) for s in seeds]
    suites = sorted(S[0]["by_suite"])
    print(name, "overall", [round(d["correct"], 4) for d in S], "mean", round(sum(d["correct"] for d in S) / len(S), 4),
          "| tokens", [d["mean_completion_tokens"] for d in S], "| missing", [d["missing"] for d in S],
          "| no final answer", [d["no_final_answer"] for d in S])
    for u in suites:
        v = [d["by_suite"][u]["correct"] for d in S]
        f = [d["by_suite"][u]["followed_format"] for d in S]
        print(f"  {u:10} n={S[0]['by_suite'][u]['n']:3}", [round(x, 3) for x in v], "mean", round(sum(v) / len(v), 4),
              "| asked format followed", round(sum(f) / len(f), 4))
PY
