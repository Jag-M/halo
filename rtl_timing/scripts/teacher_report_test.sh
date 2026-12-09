#!/usr/bin/env bash
# Does the timing report help the teacher? gpt-oss-120b on 100 weak-family training tasks, with and without it.
set -uo pipefail
cd "$(dirname "$0")/.."
KEY="${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY}"
for mode in blind report; do for seed in 0 1; do
  flag=""; [ "$mode" = report ] && flag="--with-report"
  python3 -m rtlbench.baseline --data data/teacher_test.jsonl --model openai/gpt-oss-120b --base-url https://openrouter.ai/api/v1 \
    --api-key "$KEY" --max-tokens 12000 --temperature 1.0 --seed $seed --parallel 12 --workers 4 $flag \
    --out runs/teacher-report-test/$mode/seed$seed > runs/teacher-report-test-$mode-$seed.log 2>&1
done; done
python3 - <<'PY'
import json, collections
for mode in ("blind", "report"):
    c = collections.Counter(); fam = collections.defaultdict(collections.Counter); n = 0
    for seed in (0, 1):
        for line in open(f"runs/teacher-report-test/{mode}/seed{seed}/scores.jsonl"):
            r = json.loads(line); n += 1
            k = "win" if r["improved"] else ("not_faster" if r["status"] == "ok" else ("wrong" if r["status"] == "not_equivalent" else "other"))
            c[k] += 1; fam[r["family"]][k] += 1
    print(f"{mode:6} win {c['win']/n:.3f} ({c['win']}/{n})  not_faster {c['not_faster']/n:.3f}  wrong {c['wrong']/n:.3f}  other {c['other']/n:.3f}")
    print("        by family win/not_faster:", {f: f"{v['win']/sum(v.values()):.2f}/{v['not_faster']/sum(v.values()):.2f}" for f, v in sorted(fam.items())})
PY
