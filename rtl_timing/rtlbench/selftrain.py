"""Self-training file: add the model's own proof-verified answers to its previous training file.

Each run directory holds completions.jsonl and scores.jsonl from rtlbench.baseline over a task pool (an id
may end in `#k` when a task was sampled several times). A task's band is its number of proven-faster
answers in the first-pass runs (--first): tasks solved in every first-pass run get no row unless they are new
(they already have a demonstration and are already solved), every other task gets up to --per-task distinct
proven designs, fastest first. An answer is kept as the model wrote it: `Approach: ...`, then the module.

  python -m rtlbench.selftrain --pool data/m3/pool.jsonl --first runs/m3/stage1/t0.05,runs/m3/stage1/t0.3,runs/m3/stage1/t0.6 \
      --more runs/m3/stage2 --base data/m2/sft_written.jsonl --out data/m3/sft_written.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import re

from . import prompt
from .rollout import messages


def norm(code: str) -> str:
    return re.sub(r"\s+", " ", code).strip()


def load(run: str) -> list[tuple[str, dict, str]]:
    scores = {json.loads(l)["id"]: json.loads(l) for l in open(f"{run}/scores.jsonl")}
    out = []
    for line in open(f"{run}/completions.jsonl"):
        c = json.loads(line)
        if c["id"] in scores:
            out.append((c["id"].split("#")[0], scores[c["id"]], c.get("text") or ""))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--first", required=True, help="comma-separated first-pass run directories (one answer per task each)")
    ap.add_argument("--more", default="", help="comma-separated run directories of the success-guided second pass")
    ap.add_argument("--base", required=True, help="the previous training file, copied through")
    ap.add_argument("--new-prefix", default="s2041-", help="ids of tasks the previous file has no row for")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--max-rows", type=int, default=0, help="cap on the own rows added (0: no cap)")
    a = ap.parse_args()
    tasks = {json.loads(l)["id"]: json.loads(l) for l in open(a.pool)}
    first = [load(r) for r in a.first.split(",")]
    band = collections.Counter()
    for run in first:
        for tid, s, _ in run:
            band[tid] += bool(s.get("improved"))
    have = collections.defaultdict(set)          # designs the previous file already teaches, per task
    base_rows = [json.loads(l) for l in open(a.base)]
    for r in base_rows:
        code = prompt.extract(r["messages"][-1]["content"])
        if code:
            have[r["task_id"]].add(norm(code))
    wins = collections.defaultdict(dict)         # task -> design signature -> (delay, answer)
    for run in first + [load(r) for r in filter(None, a.more.split(","))]:
        for tid, s, text in run:
            code = prompt.extract(text)
            if not s.get("improved") or not code or tid not in tasks:
                continue
            m = re.match(r"\s*Approach:\s*(.+?)\s*```", text, re.S)
            if not m or text.count("```") != 2 or norm(code) in have[tid]:
                continue                          # not in the trained format, or a design the file already has
            sig = f"{s['delay_ps']:.1f}/{(s.get('area') or 0):.1f}"
            answer = f"Approach: {m.group(1).strip()}\n\n```verilog\n{code.rstrip()}\n```"
            if sig not in wins[tid] or len(answer) < len(wins[tid][sig][1]):
                wins[tid][sig] = (s["delay_ps"], answer)
    stats = collections.Counter()
    # Which designs go in, and in what order when --max-rows caps the file: never-solved tasks first, then
    # tasks solved once, twice, ..., then new tasks solved every time; one design per task before any second.
    picks = []
    for tid, designs in wins.items():
        is_new = tid.startswith(a.new_prefix)
        solved = band[tid] == len(first)
        if solved and not is_new:
            stats["tasks_skipped_already_solved"] += 1
            continue
        for rank, (delay, answer) in enumerate(sorted(designs.values())[:1 if solved else a.per_task]):
            picks.append((rank, band[tid], tid, answer))
    picks.sort(key=lambda p: (p[0], p[1], p[2]))
    if a.max_rows and len(picks) > a.max_rows:
        stats["own_rows_left_out_by_cap"] = len(picks) - a.max_rows
        picks = picks[:a.max_rows]
    with open(a.out, "w") as out:
        for r in base_rows:
            out.write(json.dumps(r) + "\n")
        stats["previous_rows"] = len(base_rows)
        for rank, b, tid, answer in picks:
            task = tasks[tid]
            out.write(json.dumps({"messages": messages(task, None) + [{"role": "assistant", "content": answer}],
                                  "task_id": tid, "family": task["family"], "source": "own proven answer"}) + "\n")
            stats["own_rows"] += 1
            stats[f"own:{task['family']}"] += 1
            stats["own_rows_new_tasks" if tid.startswith(a.new_prefix) else "own_rows_earlier_tasks"] += 1
            stats[f"own_rows_band_{b}"] += 1
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
