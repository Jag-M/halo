"""One round of unsupervised RL data: sample, prove, reward, archive, write Halo's offline-GRPO rows.

  python -m rtlbench.rollout --tasks data/train.jsonl --out runs/round0 --archive data/archive.json \
      --model openai/gpt-oss-20b --base-url URL --api-key KEY --samples 8

Half of each task's samples (when the archive already holds a proven design) use the "improve" prompt,
which shows the fastest design found so far and asks for a faster or different one.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from . import prompt, reward
from .baseline import chat
from .teacher import check_one

IMPROVE = """

The fastest proven rewrite found so far has a critical path of {delay:.0f} ps (the original: {naive:.0f} ps):

```verilog
{code}```

Find a rewrite that is faster than this one, or one that reaches a similar delay with a different architecture."""


def messages(task: dict, best: dict | None) -> list[dict]:
    msgs = prompt.build(task["naive"], False, task.get("sequential", False), task.get("latency", 0))
    if best and best.get("code"):
        msgs[-1]["content"] += IMPROVE.format(delay=best["delay_ps"], naive=task["naive_delay"], code=best["code"])
    return msgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="none")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--improve-share", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--source", default="policy")
    ap.add_argument("--task-parallel", type=int, default=4, help="tasks in flight at once")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    tasks = [json.loads(l) for l in open(a.tasks)]
    if a.limit:
        tasks = tasks[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    archive = reward.Archive(a.archive)
    done = {json.loads(l)["id"] for l in open(out / "groups.jsonl")} if (out / "groups.jsonl").exists() else set()
    n_imp = int(a.samples * a.improve_share)
    t0 = time.time()
    stats = {"groups": 0, "mixed": 0, "any_win": 0, "samples": 0, "wins": 0, "new_designs": 0, "records": 0}
    lock = threading.Lock()
    todo = [t for t in tasks if t["id"] not in done]
    with ThreadPoolExecutor(a.parallel) as tp, ProcessPoolExecutor(a.workers) as pp, \
            ThreadPoolExecutor(a.task_parallel) as tasks_pool, \
            open(out / "groups.jsonl", "a") as fg, open(out / "offline_grpo.jsonl", "a") as fo:

        def run(task: dict) -> None:
            with lock:
                best = archive.best(task["id"])
            plans = [("improve" if (best and k < n_imp) else "fresh") for k in range(a.samples)]
            convs = {"fresh": messages(task, None), "improve": messages(task, best)}
            gens = list(tp.map(lambda kp: chat(a.base_url, a.api_key, a.model, convs[kp[1]], a.max_tokens,
                                               a.temperature, kp[0] + a.seed), enumerate(plans)))
            rows = list(pp.map(check_one, [(task, p, g) for p, g in zip(plans, gens)]))
            for row, g in zip(rows, gens):
                row["reasoning"] = g.get("reasoning", "")
            with lock:
                # each prompt kind is its own group: GRPO compares completions of one prompt
                for kind in ("fresh", "improve"):
                    idx = [i for i, p in enumerate(plans) if p == kind]
                    if not idx:
                        continue
                    scored = reward.group_rewards(task, [rows[i] for i in idx], archive)
                    for i, sc in zip(idx, scored):
                        rows[i].update(rl_reward=sc["reward"], reward_parts=sc["parts"], sig=sc["sig"])
                    rs = [sc["reward"] for sc in scored]
                    stats["groups"] += 1
                    stats["mixed"] += len(set(rs)) > 1
                    stats["any_win"] += max(rs) > 0
                    comps = []
                    for i in idx:
                        msg = {"role": "assistant", "content": rows[i]["text"]}
                        if rows[i]["reasoning"]:
                            msg["thinking"] = rows[i]["reasoning"]
                        comps.append([msg])
                    fo.write(json.dumps({"prompt": convs[kind], "completions": comps, "rewards": rs,
                                         "task_id": task["id"], "kind": kind}) + "\n")
                for row in rows:
                    stats["samples"] += 1
                    stats["wins"] += row["rl_reward"] > 0
                    stats["records"] += row["reward_parts"]["record"] > 0
                    if row["rl_reward"] > 0 and archive.add(task["id"], row, a.source):
                        stats["new_designs"] += 1
                fg.write(json.dumps({"id": task["id"], "family": task["family"], "rows": rows}) + "\n")
                fg.flush(); fo.flush()
                archive.save()
                print(json.dumps({**stats, "seconds": round(time.time() - t0)}), flush=True)

        list(tasks_pool.map(run, todo))
    (out / "summary.json").write_text(json.dumps({**stats, "archive": archive.stats()}, indent=1))


if __name__ == "__main__":
    main()
