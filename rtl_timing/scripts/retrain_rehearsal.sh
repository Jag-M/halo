#!/usr/bin/env bash
# Retrain rehearsal: run the released recipe again from a fresh clone (train/modal_retrain.py), then score the
# retrained model on the eval set and the blind set, three seeds, and print it beside the released model.
#   retrain_rehearsal.sh CLONE_DIR [NAME]
set -uo pipefail
cd "$(dirname "$0")/.."
CLONE=$1; NAME=${2:-m4r}
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
(cd train && REHEARSAL_CHECKOUT="$CLONE" $M run --detach modal_retrain.py --out "checkpoints/$NAME") > "runs/modal_$NAME.log" 2>&1 \
  || { echo "retraining failed"; tr '\r' '\n' < "runs/modal_$NAME.log" | grep -i -E "Error|Traceback|refus|not empty|exit code" | tail -8; exit 1; }
tr '\r' '\n' < "runs/modal_$NAME.log" | grep -E "train_runtime|merged model|exit code" | cut -c1-200 | tail -3
cat data/eval_all.jsonl data/blind.jsonl > data/eval_blind.jsonl
$M volume put --force halo-rtl data/eval_blind.jsonl /data/eval_blind.jsonl > /dev/null 2>&1 || { echo "upload failed"; exit 1; }
FAMILY=mistral TEMPERATURE=0.05 DATA=data/eval_blind.jsonl bash scripts/eval_seeds.sh "$NAME" "$NAME=/mnt/halo/checkpoints/$NAME/merged" "0,1,2" || exit 1
python3 - "$NAME" <<'PY'
import collections, json, sys
name = sys.argv[1]
ev = {json.loads(l)["id"]: json.loads(l) for l in open("data/eval_all.jsonl")}
bl = {json.loads(l)["id"]: json.loads(l) for l in open("data/blind.jsonl")}
def scores(path): return {json.loads(l)["id"]: json.loads(l) for l in open(path)}
win = lambda s, i: bool(s[i].get("improved"))
R = [scores(f"runs/eval-modal-{name}/{name}/seed{s}/scores.jsonl") for s in (0, 1, 2)]
M4e = [scores(f"runs/eval-modal-m4/m4/seed{s}/scores.jsonl") for s in (0, 1, 2)]
M4b = [scores(f"runs/eval-modal-blind/m4/seed{s}/scores.jsonl") for s in (0, 1, 2)]
for label, ids, old in (("eval (279)", ev, M4e), ("blind (300)", bl, M4b)):
    r = [sum(win(s, i) for i in ids) / len(ids) for s in R]; o = [sum(win(s, i) for i in ids) / len(ids) for s in old]
    print(f"{label}: retrained {[round(100 * x, 1) for x in r]} mean {100 * sum(r) / 3:.1f}% | released M4 {[round(100 * x, 1) for x in o]} mean {100 * sum(o) / 3:.1f}%")
    fam = collections.defaultdict(lambda: [0, 0, 0])
    for i in ids:
        f = ids[i]["family"]; fam[f][0] += 3; fam[f][1] += sum(win(s, i) for s in R); fam[f][2] += sum(win(s, i) for s in old)
    print("   by family, retrained / released:", {f: f"{b / a:.2f}/{c / a:.2f}" for f, (a, b, c) in sorted(fam.items())})
PY
