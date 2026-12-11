#!/usr/bin/env bash
# A blind test set: new tasks from a new seed, sharing no structure with any task used so far (training,
# self-training, eval, development), and used for no decision. Base and tuned model, three seeds each,
# temperature 0.05, every answer proof-checked.
#   blind_test.sh [N] [SEED] [TUNED]      defaults: 300, 2050, m4
set -uo pipefail
cd "$(dirname "$0")/.."
N=${1:-300}; SEED=${2:-2050}; TUNED=${3:-m4}
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
if [ ! -s data/blind.jsonl ]; then
  # normalize, shift_add_mul and mac have no unused structures left, so they are not asked for
  python3 -m rtlbench.generate --n "$N" --seed "$SEED" --min-headroom 0.15 --workers 4 \
    --families abs_diff,fir,minmax,mod_const,pipeline,popcount,prefix_scan,retime,ripple_arith,serial_shift,xor_network \
    --exclude data/m4/pool.jsonl,data/eval_all.jsonl,data/dev.jsonl,data/dev_weak.jsonl,data/dev_other.jsonl \
    --out data/blind.jsonl > data/blind.gen.log 2>&1 || { echo "task generation failed"; tail -3 data/blind.gen.log; exit 1; }
fi
python3 - <<'PY' || exit 1
import collections, json
key = lambda r: r["family"] + "|" + json.dumps(r["params"], sort_keys=True)
blind = [json.loads(l) for l in open("data/blind.jsonl")]
used = set()
for f in ("data/m4/pool.jsonl", "data/eval_all.jsonl", "data/dev.jsonl", "data/dev_weak.jsonl", "data/dev_other.jsonl"):
    used |= {key(json.loads(l)) for l in open(f)}
bad = sum(key(r) in used for r in blind)
print("blind tasks:", len(blind), dict(sorted(collections.Counter(r["family"] for r in blind).items())), "| sharing a structure with an earlier task:", bad)
raise SystemExit(1 if bad or len({key(r) for r in blind}) != len(blind) else 0)
PY
$M volume put --force halo-rtl data/blind.jsonl /data/blind.jsonl > /dev/null 2>&1 || { echo "upload failed"; exit 1; }
FAMILY=mistral TEMPERATURE=0.05 DATA=data/blind.jsonl bash scripts/eval_seeds.sh blind \
  "mbase=mistralai/Ministral-3-14B-Instruct-2512-BF16,$TUNED=/mnt/halo/checkpoints/$TUNED/merged" "0,1,2" || exit 1
python3 - "$TUNED" <<'PY'
import collections, json, math, sys
tuned = sys.argv[1]
tasks = {json.loads(l)["id"]: json.loads(l) for l in open("data/blind.jsonl")}
def scores(name): return [{json.loads(l)["id"]: json.loads(l) for l in open(f"runs/eval-modal-blind/{name}/seed{s}/scores.jsonl")} for s in (0, 1, 2)]
def wilson(k, n):
    p = k / n; z = 1.96; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * (c - h):.0f}-{100 * (c + h):.0f}%"
B, T = scores("mbase"), scores(tuned)
win = lambda s, i: bool(s[i].get("improved"))
for name, S in (("base", B), (tuned, T)):
    r = [sum(win(s, i) for i in tasks) / len(tasks) for s in S]
    print(f"{name}: seeds {[round(100 * x, 1) for x in r]} mean {100 * sum(r) / 3:.1f}% of {len(tasks)} blind tasks")
fam = collections.defaultdict(list)
for i, t in tasks.items():
    fam[t["family"]].append(i)
print("family         tasks  base   tuned  (95% interval for the tuned rate, treating tasks as the sample)")
for f, ids in sorted(fam.items()):
    b = sum(win(s, i) for s in B for i in ids) / (3 * len(ids)); k = sum(win(s, i) for s in T for i in ids) / 3
    print(f"{f:14} {len(ids):4}  {100 * b:5.1f}  {100 * k / len(ids):5.1f}  {wilson(round(k), len(ids))}")
seq = [i for i, t in tasks.items() if t.get("sequential")]; comb = [i for i in tasks if i not in set(seq)]
for label, ids in (("combinational", comb), ("sequential", seq)):
    print(f"{label} ({len(ids)}): base {100 * sum(win(s, i) for s in B for i in ids) / (3 * len(ids)):.1f}%, tuned {100 * sum(win(s, i) for s in T for i in ids) / (3 * len(ids)):.1f}%")
PY
