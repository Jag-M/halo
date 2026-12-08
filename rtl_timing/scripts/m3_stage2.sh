#!/usr/bin/env bash
# Self-training round for Ministral, stages 2 and 3.
#   2. success-guided sampling: more M2 answers at temperature 0.6 for the tasks stage 1 solved only some of
#      the time (4 more for 1 win of 3, 3 more for 2 of 3), 2 more for never-solved tasks, none for tasks
#      solved every time; every answer proof-checked
#   3. build data/m3/sft_written.jsonl (rtlbench.selftrain), train from the base, merge, then sample M3 on
#      the eval and development sets and on the general-ability questions (seeds 0,1,2, temperature 0.05)
set -uo pipefail
cd "$(dirname "$0")/.."
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
FIRST=runs/m3/stage1/t0.05,runs/m3/stage1/t0.3,runs/m3/stage1/t0.6
python3 - "$FIRST" <<'PY' || exit 1
import collections, json, sys
tasks = [json.loads(l) for l in open("data/m3/pool.jsonl")]
wins = collections.Counter()
runs = sys.argv[1].split(",")
for r in runs:
    for l in open(f"{r}/scores.jsonl"):
        s = json.loads(l); wins[s["id"]] += bool(s.get("improved"))
extra = {0: 2, 1: 4, 2: 3, 3: 0}          # most samples where success is intermediate, a floor for the unsolved
n = 0
with open("data/m3/stage2.jsonl", "w") as f:
    for t in tasks:
        for k in range(1, extra[wins[t["id"]]] + 1):
            f.write(json.dumps({**t, "id": f"{t['id']}#{k}", "seed": k}) + "\n"); n += 1
print("stage 2 samples:", n, {w: sum(1 for t in tasks if wins[t["id"]] == w) for w in range(4)})
PY
$M volume put --force halo-rtl data/m3/stage2.jsonl /data/m3_stage2.jsonl > /dev/null 2>&1 || { echo "upload failed"; exit 1; }
(cd train && $M run --detach modal_generate.py --family mistral --temperature 0.6 --seeds 0 --data data/m3_stage2.jsonl --out evals/m3s2 \
  --models "m2=/mnt/halo/checkpoints/m2/merged") > runs/modal_m3s2.log 2>&1 || { echo "stage 2 sampling failed"; tr '\r' '\n' < runs/modal_m3s2.log | grep -i -E "Error|Traceback" | tail -5; exit 1; }
mkdir -p runs/m3/stage2
$M volume get --force halo-rtl /evals/m3s2/m2/seed0/completions.jsonl runs/m3/stage2/completions.jsonl > /dev/null 2>&1
flock runs/.check.lock python3 -m rtlbench.baseline --data data/m3/stage2.jsonl --model m2 --phase check --workers 4 --out runs/m3/stage2 > runs/m3/stage2/check.log 2>&1
python3 -c "
import json, collections
s=[json.loads(l) for l in open('runs/m3/stage2/scores.jsonl')]
print('stage 2:', sum(bool(x.get('improved')) for x in s), 'of', len(s), 'proven faster', dict(collections.Counter(x['status'] for x in s)))
t=collections.defaultdict(int)
for x in s: t[x['id'].split('#')[0]] += bool(x.get('improved'))
print('tasks sampled', len(t), 'with at least one new win', sum(v>0 for v in t.values()))"
python3 -m rtlbench.selftrain --pool data/m3/pool.jsonl --first "$FIRST" --more runs/m3/stage2 \
  --base data/m2/sft_written.jsonl --out data/m3/sft_written.jsonl | tr '\n' ' ' || exit 1
echo
python3 - <<'PY' || exit 1
import json
key = lambda r: r["family"] + "|" + json.dumps(r["params"], sort_keys=True)
held = {key(json.loads(l)) for f in ("data/eval_all.jsonl", "data/dev.jsonl") for l in open(f)}
pool = {json.loads(l)["id"]: json.loads(l) for l in open("data/m3/pool.jsonl")}
rows = [json.loads(l) for l in open("data/m3/sft_written.jsonl")]
bad = sum(r["task_id"] in pool and key(pool[r["task_id"]]) in held for r in rows)
print("rows", len(rows), "| rows whose task shares a structure with an eval or development item:", bad)
raise SystemExit(1 if bad else 0)
PY
$M volume put --force halo-rtl train/modal/m3_sft_written.yaml /configs/m3_sft_written.yaml > /dev/null 2>&1 || { echo "config upload failed"; exit 1; }
$M volume put --force halo-rtl data/m3/sft_written.jsonl /rounds/m3/sft_written.jsonl > /dev/null 2>&1 || { echo "data upload failed"; exit 1; }
(cd train && $M run --detach modal_train.py --config configs/m3_sft_written.yaml --method sft --full --merge checkpoints/m3) > runs/modal_m3.log 2>&1 \
  || { echo "training failed"; tr '\r' '\n' < runs/modal_m3.log | grep -i -E "Error|Traceback|refus" | tail -8; exit 1; }
tr '\r' '\n' < runs/modal_m3.log | grep -o "'train_runtime': '[0-9.]*'" | tail -1
FAMILY=mistral TEMPERATURE=0.05 OUT=general-m bash scripts/general_check.sh "m3=/mnt/halo/checkpoints/m3/merged" "0,1,2" > runs/m3_general.out 2>&1 &
FAMILY=mistral TEMPERATURE=0.05 DATA=data/eval_dev.jsonl bash scripts/eval_seeds.sh m3 "m3=/mnt/halo/checkpoints/m3/merged" "0,1,2" > runs/m3_eval.out 2>&1
wait
cat runs/m3_general.out runs/m3_eval.out
python3 - <<'PY'
import collections, json
ev = {json.loads(l)["id"] for l in open("data/eval_all.jsonl")}
dev = {json.loads(l)["id"]: json.loads(l) for l in open("data/dev.jsonl")}
def scores(path): return {json.loads(l)["id"]: json.loads(l) for l in open(path)}
win = lambda s, i: bool(s[i].get("improved"))
for name in ("m2", "m3"):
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
