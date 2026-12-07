"""Build a supervised file that mixes the policy's own proven wins with a teacher's proven rewrites.

  python -m rtlbench.distill --own data/r3/sft_wins.jsonl --teacher data/teacher/samples.jsonl \
      --tasks data/train_all.jsonl --out data/r4/sft_distill.jsonl

A teacher row keeps its reasoning (or, failing that, its written derivation or one-line approach) and
its proven module as the answer. Per task it keeps up to --per-task distinct teacher designs, fastest
first, plus the fastest proven design from each --extra file. Every row was proof-checked.

--written builds the file for a student with no reasoning channel (Ministral 3): the answer is the teacher's
short written explanation, then the module.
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


def derivation(text: str) -> str:
    """The prose a `derivation` teacher wrote between its `Derivation:` heading and the code block."""
    m = re.search(r"Derivation:\**\s*(.*?)```", text or "", re.S)
    return m.group(1).strip() if m else ""


def thinking(r: dict) -> str:
    return r.get("reasoning") or derivation(r.get("text", "")) or approach(r.get("text", ""))


def written(r: dict) -> str:
    """The short explanation the teacher wrote in its visible answer: its `Approach:` line or its derivation."""
    return approach(r.get("text", "")) or derivation(r.get("text", ""))


def sft_row(task: dict, r: dict, as_text: bool = False) -> dict:
    code = "```verilog\n" + r["code"].rstrip("\n") + "\n```"
    if as_text:      # a student with no reasoning channel: the explanation is part of the answer itself
        answer = {"role": "assistant", "content": f"Approach: {written(r)}\n\n{code}"}
    else:
        answer = {"role": "assistant", "content": code, "thinking": thinking(r)}
    return {"messages": messages(task, None) + [answer], "task_id": task["id"],
            "family": task["family"], "source": r.get("model", "teacher")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", default="", help="rows from rtlbench.wins, copied through")
    ap.add_argument("--teacher", required=True, help="comma-separated teacher samples.jsonl files")
    ap.add_argument("--extra", default="", help="comma-separated teacher files whose fastest proven design per "
                    "task is always kept, on top of --per-task (answers with a written derivation)")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--min-thinking", type=int, default=0,
                    help="drop teacher rows whose reasoning is shorter than this many characters")
    ap.add_argument("--max-tokens", type=int, default=7000, help="drop teacher answers longer than this")
    ap.add_argument("--written", action="store_true", help="for a student with no reasoning channel: each answer is "
                    "`Approach: <the teacher's written explanation>` then the module, with no `thinking` field; "
                    "--min-thinking then applies to that explanation")
    ap.add_argument("--extra-max-lines", type=int, default=0, help="keep an --extra design only if its module has at "
                    "most this many lines (0: no limit)")
    ap.add_argument("--extra-no-functions", action="store_true", help="skip --extra designs that use a Verilog function")
    a = ap.parse_args()
    tasks = {json.loads(l)["id"]: json.loads(l) for l in open(a.tasks)}
    explain = written if a.written else thinking
    best: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    stats_dropped = [0]
    for path in a.teacher.split(","):
        for line in open(path):
            r = json.loads(line)
            if not r.get("improved") or not r.get("code") or r["id"] not in tasks:
                continue
            if len(explain(r)) < a.min_thinking or (r.get("tokens") or 0) > a.max_tokens:
                stats_dropped[0] += 1
                continue
            sig = f"{r.get('gates')}/{r['delay_ps']:.1f}/{(r.get('area') or 0):.1f}"
            cur = best[r["id"]].get(sig)
            if cur is None or (r.get("tokens") or 0) < (cur.get("tokens") or 0):   # same circuit: keep the shorter answer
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
            fastest = min(d["delay_ps"] for d in designs.values())
            # among designs within 5% of the fastest, the one reached with the least reasoning comes first
            order = sorted(designs.values(), key=lambda r: (r["delay_ps"] > 1.05 * fastest, r.get("tokens") or 0, r["delay_ps"]))
            for r in order[:a.per_task]:
                out.write(json.dumps(sft_row(task, r, a.written)) + "\n")
                stats["teacher_rows"] += 1
                stats[f"teacher:{task['family']}"] += 1
            stats["teacher_tasks"] += 1
        # --extra: the fastest proven design per task, whatever --per-task already chose. Their token
        # counts include hidden reasoning, so the --max-tokens filter does not apply to them.
        for path in filter(None, a.extra.split(",")):
            top: dict[str, dict] = {}
            for line in open(path):
                r = json.loads(line)
                if not r.get("improved") or not r.get("code") or r["id"] not in tasks:
                    continue
                if len(explain(r)) < a.min_thinking:
                    stats_dropped[0] += 1
                    continue
                if a.extra_no_functions and re.search(r"\bfunction\b", r["code"]):
                    continue
                if a.extra_max_lines and r["code"].count("\n") > a.extra_max_lines:
                    continue
                if r["id"] not in top or r["delay_ps"] < top[r["id"]]["delay_ps"]:
                    top[r["id"]] = r
            for tid, r in top.items():
                out.write(json.dumps(sft_row(tasks[tid], r, a.written)) + "\n")
                stats["extra_rows"] += 1
                stats[f"extra:{tasks[tid]['family']}"] += 1
    stats["teacher_rows_dropped_by_filters"] = stats_dropped[0]
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
