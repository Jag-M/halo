#!/usr/bin/env bash
# One self-training round for Ministral, end to end (the procedure of scripts/m3_stage1.sh and m3_stage2.sh
# with the names as arguments):
#   selftrain_round.sh PREV NEW PREV_POOL SEED FAMILIES [N_NEW] [MAX_ROWS]
#   e.g. selftrain_round.sh m3 m4 data/m3/pool.jsonl 2042 xor_network,fir,prefix_scan,minmax,mod_const,retime 240 500
# 1. N_NEW new tasks for FAMILIES, sharing no structure with any earlier task, eval or development item
# 2. first pass: one answer from PREV per pool task at temperatures 0.05, 0.3, 0.6, proof-checked
# 3. second pass at 0.6: 4 more answers for tasks solved once, 3 for twice, 2 for never, none for always
# 4. data/NEW/sft_written.jsonl = data/PREV/sft_written.jsonl + PREV's own proven answers (rtlbench.selftrain)
# 5. train NEW from the base, merge, sample it on the eval and development sets and on the general-ability
#    questions (seeds 0,1,2, temperature 0.05), proof-check, print PREV against NEW
set -uo pipefail
cd "$(dirname "$0")/.."
PREV=$1; NEW=$2; PREV_POOL=$3; SEED=$4; FAMILIES=$5; N_NEW=${6:-240}; MAX_ROWS=${7:-500}
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
TEMPS=0.05,0.3,0.6
mkdir -p "data/$NEW" "runs/$NEW"
if [ ! -s "data/$NEW/new_tasks.jsonl" ]; then
  python3 -m rtlbench.generate --n "$N_NEW" --seed "$SEED" --min-headroom 0.15 --workers 4 --families "$FAMILIES" \
    --exclude "$PREV_POOL,data/eval_all.jsonl,data/dev.jsonl,data/dev_weak.jsonl,data/dev_other.jsonl" \
    --out "data/$NEW/new_tasks.jsonl" > "data/$NEW/new_tasks.gen.log" 2>&1 || { echo "task generation failed"; tail -3 "data/$NEW/new_tasks.gen.log"; exit 1; }
fi
cat "$PREV_POOL" "data/$NEW/new_tasks.jsonl" > "data/$NEW/pool.jsonl"
echo "pool: $(wc -l < "$PREV_POOL") earlier tasks + $(wc -l < "data/$NEW/new_tasks.jsonl") new = $(wc -l < "data/$NEW/pool.jsonl")"
$M volume put --force halo-rtl "data/$NEW/pool.jsonl" "/data/${NEW}_pool.jsonl" > /dev/null 2>&1 || { echo "upload failed"; exit 1; }
(cd train && $M run --detach modal_generate.py --family mistral --temperatures "$TEMPS" --seeds 0 --data "data/${NEW}_pool.jsonl" --out "evals/${NEW}s1" \
  --models "$PREV=/mnt/halo/checkpoints/$PREV/merged") > "runs/modal_${NEW}s1.log" 2>&1 || { echo "first-pass sampling failed"; tr '\r' '\n' < "runs/modal_${NEW}s1.log" | grep -i -E "Error|Traceback" | tail -5; exit 1; }
FIRST=""
for t in ${TEMPS//,/ }; do
  dir="runs/$NEW/stage1/t$t"; mkdir -p "$dir"; FIRST="$FIRST${FIRST:+,}$dir"
  $M volume get --force halo-rtl "/evals/${NEW}s1/$PREV/t$t/seed0/completions.jsonl" "$dir/completions.jsonl" > /dev/null 2>&1
  flock runs/.check.lock python3 -m rtlbench.baseline --data "data/$NEW/pool.jsonl" --model "$PREV" --phase check --workers 4 --out "$dir" > "$dir/check.log" 2>&1
done
python3 - "$FIRST" "$NEW" "s$SEED-" <<'PY' || exit 1
import collections, json, sys
runs, new, prefix = sys.argv[1].split(","), sys.argv[2], sys.argv[3]
tasks = [json.loads(l) for l in open(f"data/{new}/pool.jsonl")]
wins = collections.Counter()
for r in runs:
    s = [json.loads(l) for l in open(f"{r}/scores.jsonl")]
    print(f"first pass {r.rsplit('/', 1)[1]}: {sum(bool(x.get('improved')) for x in s)}/{len(s)} proven faster")
    for x in s:
        wins[x["id"]] += bool(x.get("improved"))
print("tasks by wins out of 3:", {w: sum(1 for t in tasks if wins[t["id"]] == w) for w in range(4)},
      "| new tasks:", {w: sum(1 for t in tasks if wins[t["id"]] == w and t["id"].startswith(prefix)) for w in range(4)})
fam = collections.defaultdict(collections.Counter)
for t in tasks:
    fam[t["family"]][wins[t["id"]]] += 1
print("   by family:", {f: [c[w] for w in range(4)] for f, c in sorted(fam.items())})
extra = {0: 2, 1: 4, 2: 3, 3: 0}
n = 0
with open(f"data/{new}/stage2.jsonl", "w") as f:
    for t in tasks:
        for k in range(1, extra[wins[t["id"]]] + 1):
            f.write(json.dumps({**t, "id": f"{t['id']}#{k}", "seed": k}) + "\n"); n += 1
print("second-pass samples:", n)
PY
$M volume put --force halo-rtl "data/$NEW/stage2.jsonl" "/data/${NEW}_stage2.jsonl" > /dev/null 2>&1 || { echo "upload failed"; exit 1; }
(cd train && $M run --detach modal_generate.py --family mistral --temperature 0.6 --seeds 0 --data "data/${NEW}_stage2.jsonl" --out "evals/${NEW}s2" \
  --models "$PREV=/mnt/halo/checkpoints/$PREV/merged") > "runs/modal_${NEW}s2.log" 2>&1 || { echo "second-pass sampling failed"; tr '\r' '\n' < "runs/modal_${NEW}s2.log" | grep -i -E "Error|Traceback" | tail -5; exit 1; }
mkdir -p "runs/$NEW/stage2"
$M volume get --force halo-rtl "/evals/${NEW}s2/$PREV/seed0/completions.jsonl" "runs/$NEW/stage2/completions.jsonl" > /dev/null 2>&1
flock runs/.check.lock python3 -m rtlbench.baseline --data "data/$NEW/stage2.jsonl" --model "$PREV" --phase check --workers 4 --out "runs/$NEW/stage2" > "runs/$NEW/stage2/check.log" 2>&1
python3 -c "
import json, collections
s=[json.loads(l) for l in open('runs/$NEW/stage2/scores.jsonl')]
t=collections.defaultdict(int)
for x in s: t[x['id'].split('#')[0]] += bool(x.get('improved'))
print('second pass:', sum(bool(x.get('improved')) for x in s), 'of', len(s), 'proven faster | tasks sampled', len(t), 'with a new win', sum(v>0 for v in t.values()))"
python3 -m rtlbench.selftrain --pool "data/$NEW/pool.jsonl" --first "$FIRST" --more "runs/$NEW/stage2" --new-prefix "s$SEED-" \
  --base "data/$PREV/sft_written.jsonl" --out "data/$NEW/sft_written.jsonl" --max-rows "$MAX_ROWS" | tr '\n' ' ' || exit 1
echo
python3 - "$NEW" <<'PY' || exit 1
import json, sys
new = sys.argv[1]
key = lambda r: r["family"] + "|" + json.dumps(r["params"], sort_keys=True)
held = {key(json.loads(l)) for f in ("data/eval_all.jsonl", "data/dev.jsonl") for l in open(f)}
pool = {json.loads(l)["id"]: json.loads(l) for l in open(f"data/{new}/pool.jsonl")}
rows = [json.loads(l) for l in open(f"data/{new}/sft_written.jsonl")]
bad = sum(r["task_id"] in pool and key(pool[r["task_id"]]) in held for r in rows)
print("rows", len(rows), "| rows whose task shares a structure with an eval or development item:", bad)
raise SystemExit(1 if bad else 0)
PY
$M volume put --force halo-rtl "train/modal/${NEW}_sft_written.yaml" "/configs/${NEW}_sft_written.yaml" > /dev/null 2>&1 || { echo "config upload failed"; exit 1; }
$M volume put --force halo-rtl "data/$NEW/sft_written.jsonl" "/rounds/$NEW/sft_written.jsonl" > /dev/null 2>&1 || { echo "data upload failed"; exit 1; }
(cd train && $M run --detach modal_train.py --config "configs/${NEW}_sft_written.yaml" --method sft --full --merge "checkpoints/$NEW") > "runs/modal_$NEW.log" 2>&1 \
  || { echo "training failed"; tr '\r' '\n' < "runs/modal_$NEW.log" | grep -i -E "Error|Traceback|refus" | tail -8; exit 1; }
tr '\r' '\n' < "runs/modal_$NEW.log" | grep -o "'train_runtime': '[0-9.]*'" | tail -1
FAMILY=mistral TEMPERATURE=0.05 OUT=general-m bash scripts/general_check.sh "$NEW=/mnt/halo/checkpoints/$NEW/merged" "0,1,2" > "runs/${NEW}_general.out" 2>&1 &
FAMILY=mistral TEMPERATURE=0.05 DATA=data/eval_dev.jsonl bash scripts/eval_seeds.sh "$NEW" "$NEW=/mnt/halo/checkpoints/$NEW/merged" "0,1,2" > "runs/${NEW}_eval.out" 2>&1
wait
cat "runs/${NEW}_general.out" "runs/${NEW}_eval.out"
python3 - "$PREV" "$NEW" <<'PY'
import collections, json, sys
ev = {json.loads(l)["id"] for l in open("data/eval_all.jsonl")}
dev = {json.loads(l)["id"]: json.loads(l) for l in open("data/dev.jsonl")}
def scores(path): return {json.loads(l)["id"]: json.loads(l) for l in open(path)}
win = lambda s, i: bool(s[i].get("improved"))
for name in sys.argv[1:3]:
    S = [scores(f"runs/eval-modal-{name}/{name}/seed{s}/scores.jsonl") for s in (0, 1, 2)]
    e = [sum(win(s, i) for i in ev) / len(ev) for s in S]
    d = [sum(win(s, i) for i in dev) / len(dev) for s in S]
    print(f"{name} eval, seeds 0-2: {[round(x, 4) for x in e]} mean {sum(e) / 3:.4f} | dev: {[round(x, 4) for x in d]} mean {sum(d) / 3:.4f}")
    for label, ids in (("eval", ev), ("dev", set(dev))):
        fam = collections.defaultdict(lambda: [0, 0])
        for s in S:
            for i in ids:
                fam[s[i]["family"]][0] += win(s, i); fam[s[i]["family"]][1] += 1
        print(f"   {label} by family:", {f: round(a / b, 2) for f, (a, b) in sorted(fam.items())})
PY
