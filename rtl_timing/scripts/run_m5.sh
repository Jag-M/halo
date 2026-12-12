#!/usr/bin/env bash
# Ministral run 5 (M4 plus the second replay set), end to end on Modal:
#   1. sample the base model's own answers to data/replay2_prompts.jsonl (tool calls parsed by the server)
#   2. build data/m5/sft_written.jsonl = data/m4/sft_written.jsonl + the answers that did what was asked
#   3. train from the base and merge
#   4. score M5: eval and blind sets (three seeds), the general check and the behaviour check
set -uo pipefail
cd "$(dirname "$0")/.."
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
BASE="mistralai/Ministral-3-14B-Instruct-2512-BF16"
[ -f data/replay2_prompts.jsonl ] || python3 -m rtlbench.replay2 --phase prompts --out data/replay2_prompts.jsonl
$M volume put --force halo-rtl data/replay2_prompts.jsonl /data/replay2_prompts.jsonl > /dev/null 2>&1 || { echo "prompt upload failed"; exit 1; }
(cd train && $M run --detach modal_general.py --models "mbase=$BASE" --data data/replay2_prompts.jsonl --out evals/replay2 --seeds 0 \
  --family mistral --temperature 0.05 --module rtlbench.behaviour --tools --max-tokens 1500) > runs/modal_replay2.log 2>&1 \
  || { echo "replay sampling failed"; tr '\r' '\n' < runs/modal_replay2.log | grep -i -E "Error|Traceback" | tail -5; exit 1; }
mkdir -p runs/replay2/mbase data/m5
$M volume get --force halo-rtl /evals/replay2/mbase/seed0/completions.jsonl runs/replay2/mbase/completions.jsonl > /dev/null 2>&1
python3 -m rtlbench.replay2 --phase rows --prompts data/replay2_prompts.jsonl --answers runs/replay2/mbase/completions.jsonl \
  --base data/m4/sft_written.jsonl --out data/m5/sft_written.jsonl | tr '\n' ' ' || exit 1
echo
$M volume put --force halo-rtl train/modal/m5_sft_written.yaml /configs/m5_sft_written.yaml > /dev/null 2>&1 || { echo "config upload failed"; exit 1; }
$M volume put --force halo-rtl data/m5/sft_written.jsonl /rounds/m5/sft_written.jsonl > /dev/null 2>&1 || { echo "data upload failed"; exit 1; }
(cd train && $M run --detach modal_train.py --config configs/m5_sft_written.yaml --method sft --full --merge checkpoints/m5) > runs/modal_m5.log 2>&1 \
  || { echo "training failed"; tr '\r' '\n' < runs/modal_m5.log | grep -i -E "Error|Traceback|refus|mismatch|tools" | tail -10 | cut -c1-300; exit 1; }
tr '\r' '\n' < runs/modal_m5.log | grep -o "'train_runtime': '[0-9.]*'" | tail -1
tr '\r' '\n' < runs/modal_m5.log | grep -i -E "tools_field|toolless|without it" | tail -3 | cut -c1-240
[ -f data/eval_blind.jsonl ] || cat data/eval_all.jsonl data/blind.jsonl > data/eval_blind.jsonl
$M volume put --force halo-rtl data/eval_blind.jsonl /data/eval_blind.jsonl > /dev/null 2>&1
FAMILY=mistral TEMPERATURE=0.05 OUT=behaviour bash scripts/behaviour_check.sh "m5=/mnt/halo/checkpoints/m5/merged" "0,1,2" > runs/m5_behaviour.out 2>&1 &
FAMILY=mistral TEMPERATURE=0.05 OUT=general-m bash scripts/general_check.sh "m5=/mnt/halo/checkpoints/m5/merged" "0,1,2" > runs/m5_general.out 2>&1 &
FAMILY=mistral TEMPERATURE=0.05 DATA=data/eval_blind.jsonl bash scripts/eval_seeds.sh m5 "m5=/mnt/halo/checkpoints/m5/merged" "0,1,2" > runs/m5_eval.out 2>&1
wait
cat runs/m5_behaviour.out runs/m5_general.out
python3 - <<'PY'
import collections, json
ev = {json.loads(l)["id"]: json.loads(l) for l in open("data/eval_all.jsonl")}
bl = {json.loads(l)["id"]: json.loads(l) for l in open("data/blind.jsonl")}
def scores(path): return {json.loads(l)["id"]: json.loads(l) for l in open(path)}
win = lambda s, i: bool(s[i].get("improved"))
R = [scores(f"runs/eval-modal-m5/m5/seed{s}/scores.jsonl") for s in (0, 1, 2)]
M4e = [scores(f"runs/eval-modal-m4/m4/seed{s}/scores.jsonl") for s in (0, 1, 2)]
M4b = [scores(f"runs/eval-modal-blind/m4/seed{s}/scores.jsonl") for s in (0, 1, 2)]
for label, ids, old in (("eval (279)", ev, M4e), ("blind (300)", bl, M4b)):
    r = [sum(win(s, i) for i in ids) / len(ids) for s in R]; o = [sum(win(s, i) for i in ids) / len(ids) for s in old]
    print(f"{label}: M5 {[round(100 * x, 1) for x in r]} mean {100 * sum(r) / 3:.1f}% | M4 {[round(100 * x, 1) for x in o]} mean {100 * sum(o) / 3:.1f}%")
    fam = collections.defaultdict(lambda: [0, 0, 0])
    for i in ids:
        f = ids[i]["family"]; fam[f][0] += 3; fam[f][1] += sum(win(s, i) for s in R); fam[f][2] += sum(win(s, i) for s in old)
    print("   by family, M5 / M4:", {f: f"{b / a:.2f}/{c / a:.2f}" for f, (a, b, c) in sorted(fam.items())})
PY
