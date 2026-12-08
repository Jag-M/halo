#!/usr/bin/env bash
# Self-training round for Ministral, stage 1: new training tasks for the weak families, then one answer per
# task from M2 at three temperatures (one model load), every answer proof-checked. Prints, per temperature,
# how many answers are proven faster, and how the tasks split by wins out of three: the mixed band is where
# stage 2 spends its samples.
set -uo pipefail
cd "$(dirname "$0")/.."
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
TEMPS=${TEMPS:-0.05,0.3,0.6}
if [ ! -s data/m3/new_tasks.jsonl ]; then
  python3 -m rtlbench.generate --n 250 --seed 2041 --min-headroom 0.15 --workers 4 \
    --families mod_const,fir,retime,prefix_scan,pipeline \
    --exclude data/train_all.jsonl,data/eval_all.jsonl,data/dev.jsonl,data/dev_weak.jsonl,data/dev_other.jsonl \
    --out data/m3/new_tasks.jsonl > data/m3/new_tasks.gen.log 2>&1 || { echo "task generation failed"; tail -3 data/m3/new_tasks.gen.log; exit 1; }
fi
cat data/train_all.jsonl data/m3/new_tasks.jsonl > data/m3/pool.jsonl
echo "pool: $(wc -l < data/train_all.jsonl) training tasks + $(wc -l < data/m3/new_tasks.jsonl) new = $(wc -l < data/m3/pool.jsonl)"
$M volume put --force halo-rtl data/m3/pool.jsonl /data/m3_pool.jsonl > /dev/null 2>&1 || { echo "upload failed"; exit 1; }
(cd train && $M run --detach modal_generate.py --family mistral --temperatures "$TEMPS" --seeds 0 --data data/m3_pool.jsonl --out evals/m3s1 \
  --models "m2=/mnt/halo/checkpoints/m2/merged") > runs/modal_m3s1.log 2>&1 || { echo "sampling failed"; tr '\r' '\n' < runs/modal_m3s1.log | grep -i -E "Error|Traceback" | tail -5; exit 1; }
for t in ${TEMPS//,/ }; do
  dir="runs/m3/stage1/t$t"; mkdir -p "$dir"
  $M volume get --force halo-rtl "/evals/m3s1/m2/t$t/seed0/completions.jsonl" "$dir/completions.jsonl" > /dev/null 2>&1
  flock runs/.check.lock python3 -m rtlbench.baseline --data data/m3/pool.jsonl --model m2 --phase check --workers 4 --out "$dir" > "$dir/check.log" 2>&1
done
python3 - "$TEMPS" <<'PY'
import collections, json, sys
temps = sys.argv[1].split(",")
S = {t: {json.loads(l)["id"]: json.loads(l) for l in open(f"runs/m3/stage1/t{t}/scores.jsonl")} for t in temps}
C = {t: {json.loads(l)["id"]: json.loads(l) for l in open(f"runs/m3/stage1/t{t}/completions.jsonl")} for t in temps}
tasks = {json.loads(l)["id"]: json.loads(l) for l in open("data/m3/pool.jsonl")}
for t in temps:
    s, c = S[t], C[t]
    n = len(s)
    print(f"temperature {t}: {sum(bool(v.get('improved')) for v in s.values())}/{n} proven faster "
          f"({sum(bool(v.get('improved')) for v in s.values()) / n:.3f}) | status {dict(collections.Counter(v['status'] for v in s.values()))} "
          f"| ran to the token limit {sum(v.get('finish') == 'length' for v in c.values())} | tokens {sum(v['usage']['completion_tokens'] for v in c.values()) / len(c):.0f}")
wins = {i: sum(bool(S[t].get(i, {}).get("improved")) for t in temps) for i in tasks}
print("tasks by wins out of", len(temps), ":", dict(sorted(collections.Counter(wins.values()).items())))
fam = collections.defaultdict(lambda: collections.Counter())
for i, w in wins.items():
    fam[tasks[i]["family"]][w] += 1
for f, c in sorted(fam.items()):
    print(f"  {f:14}", {k: c[k] for k in sorted(c)})
new = [i for i in tasks if i.startswith("s2041-")]
print("new tasks:", len(new), "by wins:", dict(sorted(collections.Counter(wins[i] for i in new).items())))
PY
