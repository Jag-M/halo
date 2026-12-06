#!/usr/bin/env bash
# Does a timing report in the prompt help? Base and run 5, with and without it, 60 items, 3 seeds each.
set -uo pipefail
cd "$(dirname "$0")/../train"
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
MODELS="base=unsloth/gpt-oss-20b-BF16,r5=/mnt/halo/checkpoints/r5/checkpoint-498"
$M volume put --force halo-rtl ../data/eval_smoke60_report.jsonl /data/eval_smoke60_report.jsonl > /dev/null 2>&1
$M run --detach modal_generate.py --models "$MODELS" --data data/eval_smoke60_report.jsonl --out evals/report --seeds 0,1,2 --modes blind,report > ../runs/modal_eval_report.log 2>&1 || { echo "sampling failed"; tr '\r' '\n' < ../runs/modal_eval_report.log | grep -i -E "Error|Traceback" | tail -5; exit 1; }
cd ..
for name in base r5; do for mode in blind report; do for seed in 0 1 2; do
  dir="runs/eval-modal-report/$name/$mode/seed$seed"; mkdir -p "$dir"
  $M volume get --force halo-rtl "/evals/report/$name/$mode/seed$seed/completions.jsonl" "$dir/completions.jsonl" > /dev/null 2>&1
  python3 -m rtlbench.baseline --data data/eval_smoke60_report.jsonl --model "$name" --phase check --workers 4 --out "$dir" > "$dir/check.log" 2>&1
done; done; done
python3 - <<'PY'
import json, collections
for name in ("base", "r5"):
    for mode in ("blind", "report"):
        c = collections.Counter(); n = 0; tok = 0
        for seed in (0, 1, 2):
            for line in open(f"runs/eval-modal-report/{name}/{mode}/seed{seed}/scores.jsonl"):
                r = json.loads(line); n += 1
                c["win" if r["improved"] else ("not_faster" if r["status"] == "ok" else ("wrong" if r["status"] == "not_equivalent" else "other"))] += 1
            tok += json.load(open(f"runs/eval-modal-report/{name}/{mode}/seed{seed}/summary.json"))["mean_completion_tokens"]
        print(f"{name:5} {mode:6} win {c['win']/n:.3f} ({c['win']}/{n})  not_faster {c['not_faster']/n:.3f}  wrong {c['wrong']/n:.3f}  other {c['other']/n:.3f}  tokens {tok/3:.0f}")
PY
