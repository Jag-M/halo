"""Build a supervised file from a round's proven wins: the policy's own best answers, nothing else.

  python -m rtlbench.wins --groups runs/round0/groups.jsonl --tasks data/train_all.jsonl --out data/r3/sft_wins.jsonl

Per task it keeps up to --per-task distinct proven designs, best reward first (fast, compact, few tokens).
Each row is {"messages": [system, user, assistant]} with the model's reasoning in the assistant's `thinking`.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from .rollout import messages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True, help="comma-separated groups.jsonl files")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-task", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=7000, help="skip answers longer than this")
    a = ap.parse_args()
    tasks = {json.loads(l)["id"]: json.loads(l) for l in open(a.tasks)}
    best: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for path in a.groups.split(","):
        for line in open(path):
            g = json.loads(line)
            for r in g["rows"]:
                if r["rl_reward"] <= 0 or r["tokens"] > a.max_tokens or not r.get("sig"):
                    continue
                cur = best[g["id"]].get(r["sig"])
                if cur is None or r["rl_reward"] > cur["rl_reward"]:
                    best[g["id"]][r["sig"]] = r
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    with open(a.out, "w") as out:
        for tid, designs in best.items():
            task = tasks[tid]
            for r in sorted(designs.values(), key=lambda r: -r["rl_reward"])[:a.per_task]:
                answer = {"role": "assistant", "content": r["text"]}
                if r.get("reasoning"):
                    answer["thinking"] = r["reasoning"]
                out.write(json.dumps({"messages": messages(task, None) + [answer], "task_id": tid,
                                      "family": task["family"]}) + "\n")
                stats["rows"] += 1
                stats["tokens"] += r["tokens"]
                stats[f"family:{task['family']}"] += 1
            stats["tasks"] += 1
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
