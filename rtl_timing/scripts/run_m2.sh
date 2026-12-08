#!/usr/bin/env bash
# Ministral run 2 (M1 plus replay rows), end to end on Modal:
#   1. sample the base model's own answers to the replay prompts (data/replay_prompts.jsonl)
#   2. build data/m2/sft_written.jsonl = data/m1/sft_written.jsonl + those answers
#   3. train and merge
#   4. sample M2 on the eval and development sets (seeds 0,1,2) and on the general-ability questions
#      (seeds 0,1,2), both at temperature 0.05; proof-check and score here
set -uo pipefail
cd "$(dirname "$0")/.."
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
BASE="mistralai/Ministral-3-14B-Instruct-2512-BF16"
[ -f data/replay_prompts.jsonl ] || python3 -m rtlbench.replay --phase prompts --out data/replay_prompts.jsonl --n 400
$M volume put --force halo-rtl data/replay_prompts.jsonl /data/replay_prompts.jsonl > /dev/null 2>&1 || { echo "prompt upload failed"; exit 1; }
(cd train && $M run --detach modal_general.py --models "mbase=$BASE" --data data/replay_prompts.jsonl --out evals/replay --seeds 0 \
  --family mistral --temperature 0.05) > runs/modal_replay.log 2>&1 || { echo "replay sampling failed"; tr '\r' '\n' < runs/modal_replay.log | grep -i -E "Error|Traceback" | tail -5; exit 1; }
mkdir -p runs/replay/mbase data/m2
$M volume get --force halo-rtl /evals/replay/mbase/seed0/completions.jsonl runs/replay/mbase/completions.jsonl > /dev/null 2>&1
python3 -m rtlbench.replay --phase rows --prompts data/replay_prompts.jsonl --answers runs/replay/mbase/completions.jsonl \
  --base data/m1/sft_written.jsonl --out data/m2/sft_written.jsonl || exit 1
$M volume put --force halo-rtl train/modal/m2_sft_written.yaml /configs/m2_sft_written.yaml > /dev/null 2>&1 || { echo "config upload failed"; exit 1; }
$M volume put --force halo-rtl data/m2/sft_written.jsonl /rounds/m2/sft_written.jsonl > /dev/null 2>&1 || { echo "data upload failed"; exit 1; }
(cd train && $M run --detach modal_train.py --config configs/m2_sft_written.yaml --method sft --full --merge checkpoints/m2) > runs/modal_m2.log 2>&1 \
  || { echo "training failed"; tr '\r' '\n' < runs/modal_m2.log | grep -i -E "Error|Traceback|refus" | tail -8; exit 1; }
tr '\r' '\n' < runs/modal_m2.log | grep -o "'train_runtime': '[0-9.]*'" | tail -1
[ -f data/eval_dev.jsonl ] || cat data/eval_all.jsonl data/dev.jsonl > data/eval_dev.jsonl
# both samplings at once; their checks take turns on the CPU (runs/.check.lock)
FAMILY=mistral TEMPERATURE=0.05 OUT=general-m bash scripts/general_check.sh "m2=/mnt/halo/checkpoints/m2/merged" "0,1,2" > runs/m2_general.out 2>&1 &
FAMILY=mistral TEMPERATURE=0.05 DATA=data/eval_dev.jsonl bash scripts/eval_seeds.sh m2 "m2=/mnt/halo/checkpoints/m2/merged" "0,1,2" > runs/m2_eval.out 2>&1
wait
cat runs/m2_general.out runs/m2_eval.out
python3 - <<'PY'
import collections, json
ev = {json.loads(l)["id"] for l in open("data/eval_all.jsonl")}
dev = {json.loads(l)["id"]: json.loads(l) for l in open("data/dev.jsonl")}
def scores(path): return {json.loads(l)["id"]: json.loads(l) for l in open(path)}
S = [scores(f"runs/eval-modal-m2/m2/seed{s}/scores.jsonl") for s in (0, 1, 2)]
win = lambda s, i: bool(s[i].get("improved"))
e = [sum(win(s, i) for i in ev) / len(ev) for s in S]
d = [sum(win(s, i) for i in dev) / len(dev) for s in S]
print(f"m2 eval, seeds 0-2: {[round(x, 4) for x in e]} mean {sum(e) / 3:.4f}   (M1: 0.6738, 0.724, 0.7276, mean 0.7085; base 0.1338)")
print(f"m2 dev, seeds 0-2: {[round(x, 4) for x in d]} mean of seeds 1-2 {sum(d[1:]) / 2:.4f}   (M1 seeds 1-2: 0.6434; base 0.0524)")
for label, ids in (("eval", ev), ("dev", set(dev))):
    fam = collections.defaultdict(lambda: [0, 0])
    for s in S:
        for i in ids:
            fam[s[i]["family"]][0] += win(s, i); fam[s[i]["family"]][1] += 1
    print(f"   {label} by family, 3 seeds:", {f: round(a / b, 2) for f, (a, b) in sorted(fam.items())})
PY
