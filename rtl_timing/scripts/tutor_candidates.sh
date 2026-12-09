#!/usr/bin/env bash
# Which open model on Nebius is the best tutor for the weak families? Same 60 tasks and prompt as the frontier check.
set -uo pipefail
cd "$(dirname "$0")/.."
for model in deepseek-ai/DeepSeek-V4-Pro-0813 zai-org/GLM-5.4 moonshotai/Kimi-K3.1-Pro deepseek-ai/DeepSeek-V4.1-Flash-1017; do
  name=$(basename "$model")
  python3 -m rtlbench.teacher --tasks data/teacher_test60.jsonl --out "data/tutor-$name" --model "$model" \
    --base-url https://api.tokenfactory.nebius.com/v1 --api-key "${NEBIUS_API_KEY:?set NEBIUS_API_KEY}" --variants derivation \
    --max-tokens 16000 --temperature -1 --parallel 10 --workers 4 >> "data/tutor-$name.log" 2>&1
  python3 - "$name" <<'PY'
import json, collections, sys
name = sys.argv[1]
rows = [json.loads(l) for l in open(f"data/tutor-{name}/samples.jsonl")]
fam = collections.defaultdict(list)
for r in rows: fam[r["family"]].append(bool(r.get("improved")))
tok = sum(r["tokens"] for r in rows)
print(name, sum(map(sum, fam.values())), "of", len(rows), {k: f"{sum(v)}/{len(v)}" for k, v in sorted(fam.items())},
      "| status", dict(collections.Counter(r["status"] for r in rows)), "| output tokens", tok,
      "| with reasoning text", sum(bool(r.get("reasoning")) for r in rows))
PY
done
