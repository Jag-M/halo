#!/usr/bin/env bash
# Re-send the requests that failed in the tutor comparison, three at a time, and print each tutor's full table.
set -uo pipefail
cd "$(dirname "$0")/.."
for model in deepseek-ai/DeepSeek-V4-Pro-0813 zai-org/GLM-5.4; do
  name=$(basename "$model")
  python3 -m rtlbench.teacher --tasks data/teacher_test60.jsonl --out "data/tutor-$name" --model "$model" \
    --base-url https://api.tokenfactory.nebius.com/v1 --api-key "${NEBIUS_API_KEY:?set NEBIUS_API_KEY}" --variants derivation \
    --max-tokens 24000 --temperature -1 --parallel 3 --workers 4 --batch 12 >> "data/tutor-$name.log" 2>&1
  python3 - "$name" <<'PY'
import json, collections, sys
name = sys.argv[1]
last = {}
for l in open(f"data/tutor-{name}/samples.jsonl"):
    r = json.loads(l); last[r["id"]] = r
rows = list(last.values())
fam = collections.defaultdict(list)
for r in rows: fam[r["family"]].append(bool(r.get("improved")))
answered = [r for r in rows if r["tokens"]]
tok = sum(r["tokens"] for r in answered)
print(name, sum(map(sum, fam.values())), "of", len(rows), {k: f"{sum(v)}/{len(v)}" for k, v in sorted(fam.items())},
      "| status", dict(collections.Counter(r["status"] for r in rows)), "| answered", len(answered), "| output tokens", tok,
      "| errors", dict(collections.Counter((r.get("error") or "")[:40] for r in rows if not r["tokens"])))
PY
done
