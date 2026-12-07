"""Collect verified rewrites from a teacher model, asking for different strategies.

  python -m rtlbench.teacher --tasks data/train.jsonl --out data/teacher \
      --model openai/gpt-oss-120b --base-url https://openrouter.ai/api/v1 --api-key KEY

Every answer goes through the proof checker. Nothing unproven is ever used for
training. Resumable: (task, variant) pairs already in samples.jsonl are skipped.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from . import checker, prompt
from .baseline import chat

FORMAT = ("\n\nStart your reply with one line beginning `Approach:` that names the technique you used, "
          "then give the module in one ```verilog code block.")

VARIANTS = {
    "plain": "",
    "three_options": ("\n\nBefore writing code, think of at least three different architectures for this function "
                      "and estimate the logic depth of each. Implement the one with the shortest critical path."),
    "unconventional": ("\n\nDo not use the first textbook structure that comes to mind. Look for a less conventional "
                       "architecture that gives a shorter critical path, for example: speculation (compute the result "
                       "for each value of a late signal and select), redundant or carry-save representations, "
                       "parallel-prefix formulations, one-hot or thermometer encodings, all-pairs comparison with "
                       "one-hot selection, table lookup or precomputation, algebraic identities and bit tricks, or "
                       "replacing hand-built logic with the synthesis tool's own arithmetic operators."),
    "area_free": ("\n\nArea does not matter here. Spend as much logic as you need (duplication, precomputation, wide "
                  "parallel structures) to make the critical path as short as possible."),
    "area_tight": "\n\nKeep the area at or below the original while shortening the critical path as much as you can.",
    "derivation": "",
}

# For a teacher whose own reasoning is not returned: it writes the derivation out, and that text is what
# the student later learns as its reasoning.
DERIVATION = ("\n\nBefore the code, write a short derivation under the heading `Derivation:` (at most 150 words): "
              "where the critical path is, how your rewrite shortens it, and why the behaviour is unchanged. For a "
              "clocked module, say why every output still matches cycle for cycle after reset, or exactly the "
              "stated number of cycles later when latency is added, including the reset values of any register you "
              "add or move. Then give the module in one ```verilog code block.")


def build(naive: str, variant: str, sequential: bool = False, latency: int = 0) -> list[dict]:
    msgs = prompt.build(naive, False, sequential, latency)
    msgs[-1]["content"] += DERIVATION if variant == "derivation" else VARIANTS[variant] + FORMAT
    return msgs


def check_one(args: tuple[dict, str, dict]) -> dict:
    task, variant, gen = args
    text = gen.get("text", "")
    cand = prompt.extract(text)
    rec = {"id": task["id"], "family": task["family"], "variant": variant, "text": text,
           "reasoning": gen.get("reasoning", ""), "error": (gen.get("error") or "")[:200],
           "tokens": gen.get("usage", {}).get("completion_tokens", 0), "finish": gen.get("finish")}
    if gen.get("error") or cand is None:
        return {**rec, "status": "no_code", "reward": 0.0}
    res = checker.check(task["naive"], cand, task["top"], want_counterexample=False,
                        sequential=task.get("sequential", False), latency=task.get("latency", 0),
                        prove_timeout=180 if task.get("sequential") else 90)
    sc = checker.score(task["naive_delay"], task["ref_delay"], res, task["naive_area"], task["ref_area"])
    return {**rec, "code": cand, "status": res.status, "detail": res.detail[:200], "delay_ps": res.delay_ps,
            "area": res.area, "gates": res.gates, **sc}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--token-param", default="max_tokens")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-failed", action="store_true", help="only tasks with no verified faster rewrite yet")
    a = ap.parse_args()
    tasks = [json.loads(l) for l in open(a.tasks)]
    if a.limit:
        tasks = tasks[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "samples.jsonl"
    done, solved = set(), set()
    if path.exists():
        for l in open(path):
            r = json.loads(l)
            if r.get("finish") is None and not r.get("tokens"):
                continue                     # the request itself failed: sample it again
            done.add((r["id"], r["variant"], r.get("model", a.model)))
            if r.get("improved"):
                solved.add(r["id"])
    t0, n_ok, n_all = time.time(), 0, 0
    with ThreadPoolExecutor(a.parallel) as tp, ProcessPoolExecutor(a.workers) as pp, open(path, "a") as f:
        for seed, variant in enumerate(a.variants.split(",")):
            todo = [t for t in tasks if (t["id"], variant, a.model) not in done
                    and not (a.only_failed and t["id"] in solved)]
            for i in range(0, len(todo), a.batch):
                chunk = todo[i:i + a.batch]
                gens = list(tp.map(lambda t: chat(a.base_url, a.api_key, a.model, build(t["naive"], variant, t.get("sequential", False), t.get("latency", 0)),
                                                  a.max_tokens, None if a.temperature < 0 else a.temperature, seed,
                                                  token_param=a.token_param), chunk))
                for rec in pp.map(check_one, [(t, variant, g) for t, g in zip(chunk, gens)]):
                    rec["model"] = a.model
                    f.write(json.dumps(rec) + "\n")
                    n_all += 1
                    n_ok += bool(rec.get("improved"))
                    if rec.get("improved"):
                        solved.add(rec["id"])
                f.flush()
                print(f"{variant}: {i + len(chunk)}/{len(todo)}  verified-faster {n_ok}/{n_all}  "
                      f"tasks solved {len(solved)}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
