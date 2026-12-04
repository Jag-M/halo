"""Build a supervised file that mixes the policy's own proven wins with a teacher's proven rewrites.

  python -m rtlbench.distill --own data/r3/sft_wins.jsonl --teacher data/teacher/samples.jsonl \
      --tasks data/train_all.jsonl --out data/r4/sft_distill.jsonl

A teacher row keeps its one-line approach as the reasoning and its proven module as the answer.
Per task it keeps up to --per-task distinct teacher designs, fastest first. Every row was proof-checked.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from .rollout import messages


def approach(text: str) -> str:
    m = re.search(r"Approach:\**\s*(.+)", text or "")
    return m.group(1).strip().strip("*").strip() if m else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", default="", help="rows from rtlbench.wins, copied through")
    ap.add_argument("--teacher", required=True, help="comma-separated teacher samples.jsonl files")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-task", type=int, default=2)
    a = ap.parse_args()
    tasks = {json.loads(l)["id"]: json.loads(l) for l in open(a.tasks)}
    best: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for path in a.teacher.split(","):
        for line in open(path):
            r = json.loads(line)
            if not r.get("improved") or not r.get("code") or r["id"] not in tasks:
                continue
            sig = f"{r.get('gates')}/{r['delay_ps']:.1f}/{(r.get('area') or 0):.1f}"
            cur = best[r["id"]].get(sig)
            if cur is None or len(r["code"]) < len(cur["code"]):
                best[r["id"]][sig] = r
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    with open(a.out, "w") as out:
        if a.own:
            for line in open(a.own):
                row = json.loads(line)
                row["source"] = "own"            # every row carries the same columns, or the loader refuses the file
                row["messages"][-1].setdefault("thinking", "")
                out.write(json.dumps(row) + "\n")
                stats["own_rows"] += 1
        for tid, designs in best.items():
            task = tasks[tid]
            for r in sorted(designs.values(), key=lambda r: r["delay_ps"])[:a.per_task]:
                answer = {"role": "assistant", "content": "```verilog\n" + r["code"].rstrip("\n") + "\n```"}
                answer["thinking"] = r.get("reasoning") or approach(r["text"])
                out.write(json.dumps({"messages": messages(task, None) + [answer], "task_id": tid,
                                      "family": task["family"], "source": r.get("model", "teacher")}) + "\n")
                stats["teacher_rows"] += 1
                stats[f"teacher:{task['family']}"] += 1
            stats["teacher_tasks"] += 1
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
