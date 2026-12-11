#!/usr/bin/env bash
# Generate fresh tasks from the benchmark's generator: circuits whose structure (family and parameters) has
# not been used anywhere in this work: not in training, self-training, the eval, the development or the blind set.
#
#   bash fresh.sh SEED [N] [OUT]        e.g.  bash fresh.sh 4242 200 /tmp/fresh.jsonl
#   then:  RTLBENCH_DATA=/tmp/fresh.jsonl bash eval.sh MODEL 0
#
# data/used_structures.jsonl lists every structure used so far. Without that exclusion the generator redraws
# known structures often (about a third of draws), because several families have few distinct circuits; three
# of them (normalize, shift_add_mul, mac) have none left and are not asked for. Needs the tools of setup.sh
# and about 10 seconds of CPU per task: each task is kept only if its reference rewrite is proven equivalent
# and at least 15% faster.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SEED=${1:?usage: bash fresh.sh SEED [N] [OUT]}; N=${2:-200}
OUT=${3:-${RTLBENCH_HOME:-$HOME/.cache/rtlbench}/fresh-$SEED.jsonl}
export RTLBENCH_TOOLS=${RTLBENCH_TOOLS:-${RTLBENCH_HOME:-$HOME/.cache/rtlbench}/tools}
mkdir -p "$(dirname "$OUT")" "$RTLBENCH_TOOLS"
bash "$HERE/setup.sh" >&2
cd "$HERE"
python -m rtlbench.generate --n "$N" --seed "$SEED" --min-headroom 0.15 --workers "$(nproc)" \
  --families abs_diff,fir,minmax,mod_const,pipeline,popcount,prefix_scan,retime,ripple_arith,serial_shift,xor_network \
  --exclude data/used_structures.jsonl --out "$OUT" >&2
echo "$OUT"
