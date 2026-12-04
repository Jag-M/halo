"""Rebuild an offline-GRPO file from a round's scored groups, weighted toward what the policy must learn.

  python -m rtlbench.reweight --groups runs/round0/groups.jsonl --tasks data/train_all.jsonl \
      --out data/r2/offline_grpo.jsonl --hard xor_network,retime,fir,mod_const,prefix_scan

Per group it keeps every proven win and a few losing samples, ranks a declined or unchanged answer below
a wrong attempt, and repeats the groups of the families named in --hard.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from .rollout import messages

GIVE_UP = -0.2      # reward of an answer with no code, or the original module returned unchanged


def gave_up(row: dict, task: dict) -> bool:
    if row["status"] == "no_code":
        return True
    unchanged = row["status"] == "ok" and row.get("delay_ps") is not None and abs(row["delay_ps"] - task["naive_delay"]) < 1.0
    return unchanged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hard", default="", help="comma-separated families whose groups are written --repeat times")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--max-losers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    tasks = {json.loads(l)["id"]: json.loads(l) for l in open(a.tasks)}
    hard = {f for f in a.hard.split(",") if f}
    rng = random.Random(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    with open(a.out, "w") as out:
        for line in open(a.groups):
            g = json.loads(line)
            task = tasks[g["id"]]
            wins = [r for r in g["rows"] if r["rl_reward"] > 0]
            if not wins:
                stats["groups_without_a_win"] += 1
                continue
            quit_rows = [r for r in g["rows"] if r["rl_reward"] <= 0 and gave_up(r, task)]
            wrong = [r for r in g["rows"] if r["rl_reward"] <= 0 and not gave_up(r, task)]
            rng.shuffle(quit_rows)
            rng.shuffle(wrong)
            losers = (quit_rows[:1] + wrong[:a.max_losers])[:a.max_losers] or (quit_rows + wrong)[:a.max_losers]
            if not losers:
                stats["groups_without_a_loser"] += 1
                if len({r["rl_reward"] for r in wins}) < 2:
                    continue
            rows = wins + losers
            completions, rewards = [], []
            for r in rows:
                msg = {"role": "assistant", "content": r["text"]}
                if r.get("reasoning"):
                    msg["thinking"] = r["reasoning"]
                completions.append([msg])
                rewards.append(r["rl_reward"] if r["rl_reward"] > 0 else (GIVE_UP if gave_up(r, task) else 0.0))
            rec = json.dumps({"prompt": messages(task, None), "completions": completions, "rewards": rewards,
                              "task_id": g["id"], "family": g["family"]})
            copies = a.repeat if g["family"] in hard else 1
            for _ in range(copies):
                out.write(rec + "\n")
            stats["groups"] += copies
            stats["rows"] += copies * len(rows)
            stats["win_rows"] += copies * len(wins)
            stats["tokens"] += copies * sum(r["tokens"] for r in rows)
            stats[f"family:{g['family']}"] += copies
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
