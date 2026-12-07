#!/usr/bin/env bash
# Confirm Ministral run M1: seeds 1 and 2 on the eval set, and the same two seeds on the development set
# (fresh items the model was never chosen on), base and tuned, in one sampling job. Prints three-seed eval
# results (seed 0 is from run_m1.sh) and the development-set results.
set -uo pipefail
cd "$(dirname "$0")/.."
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
cat data/eval_all.jsonl data/dev.jsonl > data/eval_dev.jsonl
$M volume put --force halo-rtl data/eval_dev.jsonl /data/eval_dev.jsonl > /dev/null 2>&1 || { echo "data upload failed"; exit 1; }
FAMILY=mistral TEMPERATURE=0.05 DATA=data/eval_dev.jsonl bash scripts/eval_seeds.sh m1c \
  "mbase=mistralai/Ministral-3-14B-Instruct-2512-BF16,m1=/mnt/halo/checkpoints/m1/merged" "1,2" || exit 1
python3 - <<'PY'
import collections, json
ev = {json.loads(l)["id"] for l in open("data/eval_all.jsonl")}
dev = {json.loads(l)["id"]: json.loads(l) for l in open("data/dev.jsonl")}
weak = {"retime", "pipeline", "xor_network", "fir", "prefix_scan"}
def scores(path): return {json.loads(l)["id"]: json.loads(l) for l in open(path)}
for name in ("mbase", "m1"):
    S = [scores(f"runs/eval-modal-m1/{name}/seed0/scores.jsonl")] + [scores(f"runs/eval-modal-m1c/{name}/seed{s}/scores.jsonl") for s in (1, 2)]
    e = [sum(bool(s[i].get("improved")) for i in ev if i in s) / len(ev) for s in S]
    print(f"{name} eval, seeds 0-2: {[round(x, 4) for x in e]} mean {sum(e) / 3:.4f} | items scored {[sum(i in s for i in ev) for s in S]}")
    D = S[1:]
    d = [sum(bool(s[i].get('improved')) for i in dev if i in s) / len(dev) for s in D]
    w = [sum(bool(s[i].get('improved')) for i in dev if i in s and dev[i]['family'] in weak) / sum(dev[i]['family'] in weak for i in dev) for s in D]
    o = [sum(bool(s[i].get('improved')) for i in dev if i in s and dev[i]['family'] not in weak) / sum(dev[i]['family'] not in weak for i in dev) for s in D]
    print(f"{name} dev, seeds 1-2: {[round(x, 4) for x in d]} mean {sum(d) / 2:.4f} | weak families {sum(w) / 2:.4f} | others {sum(o) / 2:.4f} | items scored {[sum(i in s for i in dev) for s in D]}")
    fam = collections.defaultdict(lambda: [0, 0])
    for s in D:
        for i in dev:
            if i in s:
                fam[dev[i]["family"]][0] += bool(s[i].get("improved")); fam[dev[i]["family"]][1] += 1
    print("   dev by family:", {f: f"{a}/{b}" for f, (a, b) in sorted(fam.items())})
    fam = collections.defaultdict(lambda: [0, 0])
    for s in S:
        for i in ev:
            if i in s:
                fam[s[i]["family"]][0] += bool(s[i].get("improved")); fam[s[i]["family"]][1] += 1
    print("   eval by family, 3 seeds:", {f: round(a / b, 2) for f, (a, b) in sorted(fam.items())})
PY
