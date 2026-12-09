#!/usr/bin/env bash
# Frontier check: gpt-6.2-sol on 60 weak-family training tasks, derivation then code, every answer proof-checked.
set -uo pipefail
cd "$(dirname "$0")/.."
python3 -m rtlbench.teacher --tasks data/teacher_test60.jsonl --out data/teacher_frontier --model gpt-6.2-sol \
  --base-url https://api.openai.com/v1 --api-key "${OPENAI_API_KEY:?set OPENAI_API_KEY}" --variants derivation \
  --token-param max_completion_tokens --max-tokens 30000 --temperature -1 --parallel 10 --workers 4 >> data/teacher_frontier.log 2>&1
python3 - <<'PY'
import json, collections
ids = {json.loads(l)["id"] for l in open("data/teacher_test60.jsonl")}
rows = [json.loads(l) for l in open("data/teacher_frontier/samples.jsonl") if json.loads(l)["id"] in ids]
fam = collections.defaultdict(list)
for r in rows: fam[r["family"]].append(bool(r.get("improved")))
tok = sum(r["tokens"] for r in rows)
print("frontier:", sum(map(sum, fam.values())), "of", len(rows), {k: f"{sum(v)}/{len(v)}" for k, v in sorted(fam.items())})
print("status", dict(collections.Counter(r["status"] for r in rows)), "| output tokens", tok, "| est cost $%.2f" % (tok * 10e-6 + len(rows) * 900 * 2e-6))
# the 120b teacher on the same tasks, from the earlier blind runs
t = collections.defaultdict(list)
for seed in (0, 1):
    for l in open(f"runs/teacher-report-test/blind/seed{seed}/scores.jsonl"):
        r = json.loads(l)
        if r["id"] in ids: t[r["family"]].append(bool(r["improved"]))
print("gpt-oss-120b, same tasks, 2 samples:", {k: f"{sum(v)}/{len(v)}" for k, v in sorted(t.items())}, "overall %.3f" % (sum(map(sum, t.values())) / sum(map(len, t.values()))))
PY
