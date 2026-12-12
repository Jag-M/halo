#!/usr/bin/env bash
# A second blind set for the released model. The first blind set was looked at when M5 was compared with M4,
# so it is no longer blind for M5. data/blind2.jsonl holds 300 new tasks (seed 2051) that share no structure
# with anything used so far, and nothing is decided from it. Base and tuned model on the blind set and the
# development set, three seeds each, temperature 0.05, every answer proof-checked.
#   blind2_test.sh [TUNED]       default m5
set -uo pipefail
cd "$(dirname "$0")/.."
TUNED=${1:-m5}
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
python3 - <<'PY' || exit 1
import collections, json
key = lambda r: r["family"] + "|" + json.dumps(r["params"], sort_keys=True)
used = {key(json.loads(l)) for l in open("data/used_structures.jsonl")}
b = [json.loads(l) for l in open("data/blind2.jsonl")]
bad = sum(key(r) in used for r in b)
print("second blind set:", len(b), dict(sorted(collections.Counter(r["family"] for r in b).items())), "| sharing a structure with an earlier task:", bad)
raise SystemExit(1 if bad or len({key(r) for r in b}) != len(b) else 0)
PY
cat data/dev.jsonl data/blind2.jsonl > data/dev_blind2.jsonl
$M volume put --force halo-rtl data/dev_blind2.jsonl /data/dev_blind2.jsonl > /dev/null 2>&1 || { echo "upload failed"; exit 1; }
FAMILY=mistral TEMPERATURE=0.05 DATA=data/dev_blind2.jsonl bash scripts/eval_seeds.sh blind2 \
  "mbase=mistralai/Ministral-3-14B-Instruct-2512-BF16,$TUNED=/mnt/halo/checkpoints/$TUNED/merged" "0,1,2" || exit 1
python3 - "$TUNED" <<'PY'
import collections, json, math, sys
tuned = sys.argv[1]
dev = {json.loads(l)["id"]: json.loads(l) for l in open("data/dev.jsonl")}
bl = {json.loads(l)["id"]: json.loads(l) for l in open("data/blind2.jsonl")}
def scores(name): return [{json.loads(l)["id"]: json.loads(l) for l in open(f"runs/eval-modal-blind2/{name}/seed{s}/scores.jsonl")} for s in (0, 1, 2)]
def wilson(k, n):
    p = k / n; z = 1.96; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * (c - h):.0f}-{100 * (c + h):.0f}%"
B, T = scores("mbase"), scores(tuned)
win = lambda s, i: bool(s[i].get("improved"))
for label, ids in ((f"second blind set ({len(bl)})", bl), (f"development set ({len(dev)})", dev)):
    for name, S in (("base", B), (tuned, T)):
        r = [sum(win(s, i) for i in ids) / len(ids) for s in S]
        print(f"{label}: {name} seeds {[round(100 * x, 1) for x in r]} mean {100 * sum(r) / 3:.1f}%")
fam = collections.defaultdict(list)
for i, t in bl.items():
    fam[t["family"]].append(i)
print("second blind set by family: tasks, base, tuned, 95% interval")
for f, ids in sorted(fam.items()):
    b = sum(win(s, i) for s in B for i in ids) / (3 * len(ids)); k = sum(win(s, i) for s in T for i in ids) / 3
    print(f"  {f:14} {len(ids):4}  {100 * b:5.1f}  {100 * k / len(ids):5.1f}  {wilson(round(k), len(ids))}")
seq = [i for i, t in bl.items() if t.get("sequential")]; comb = [i for i in bl if i not in set(seq)]
for label, ids in (("combinational", comb), ("sequential", seq)):
    print(f"  {label} ({len(ids)}): base {100 * sum(win(s, i) for s in B for i in ids) / (3 * len(ids)):.1f}%, tuned {100 * sum(win(s, i) for s in T for i in ids) / (3 * len(ids)):.1f}%")
PY
