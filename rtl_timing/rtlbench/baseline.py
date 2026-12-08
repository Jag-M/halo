"""Run a model over a benchmark file and score every answer with the checker.

  python -m rtlbench.baseline --data data/eval.jsonl --model qwen3-4b \
      --base-url http://127.0.0.1:8080/v1 --out runs/qwen3-4b --no-think

Any OpenAI-compatible endpoint works. The key is read from --api-key-env.
Generation and checking are separate phases, so answers can be re-scored.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from . import checker, prompt


def chat(base_url: str, key: str, model: str, messages: list[dict], max_tokens: int,
         temperature: float | None, seed: int, timeout: float = 1800, token_param: str = "max_tokens") -> dict:
    payload = {"model": model, "messages": messages, token_param: max_tokens, "seed": seed}
    if temperature is not None:
        payload["temperature"] = temperature
    body = json.dumps(payload).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read())
            msg = d["choices"][0]["message"]
            return {"text": msg.get("content") or "", "usage": d.get("usage", {}),
                    "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
                    "finish": d["choices"][0].get("finish_reason")}
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:300]!r}"
        except Exception as e:  # noqa: BLE001 - report and retry
            err = repr(e)
        # a rate limit needs a real pause; other failures retry quickly
        time.sleep(20 * (attempt + 1) if "429" in err else 2 * (attempt + 1))
    return {"text": "", "usage": {}, "error": err}


def score_one(args: tuple[dict, str]) -> dict:
    item, text = args
    cand = prompt.extract(text)
    base = {"id": item["id"], "family": item["family"]}
    if cand is None:
        return {**base, "status": "no_code", "reward": 0.0, "recovered": 0.0, "improved": False}
    res = checker.check(item["naive"], cand, item["top"], sequential=item.get("sequential", False),
                        latency=item.get("latency", 0), prove_timeout=180 if item.get("sequential") else 90)
    sc = checker.score(item["naive_delay"], item["ref_delay"], res, item["naive_area"], item["ref_area"])
    return {**base, "status": res.status, "detail": res.detail[:300], "delay_ps": res.delay_ps,
            "area": res.area, "naive_delay": item["naive_delay"], "ref_delay": item["ref_delay"], **sc}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    out = {
        "items": n,
        "compiles": sum(r["status"] not in ("no_code", "screen", "lint", "elaborate") for r in rows) / n,
        "proven_equivalent": len(ok) / n,
        "faster_and_equivalent": sum(r["improved"] for r in rows) / n,
        "mean_reward": statistics.fmean(r["reward"] for r in rows),
        "status_counts": dict(collections.Counter(r["status"] for r in rows)),
        "by_family": {},
    }
    fam = collections.defaultdict(list)
    for r in rows:
        fam[r["family"]].append(r)
    for f, rs in sorted(fam.items()):
        out["by_family"][f] = {"n": len(rs), "equivalent": sum(r["status"] == "ok" for r in rs) / len(rs),
                               "faster": sum(r["improved"] for r in rs) / len(rs),
                               "reward": round(statistics.fmean(r["reward"] for r in rs), 3)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="run directory")
    ap.add_argument("--model", default="")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--temperature", type=float, default=0.0, help="negative: leave the provider default")
    ap.add_argument("--token-param", default="max_tokens", help="max_completion_tokens for OpenAI reasoning models")
    ap.add_argument("--api-key", default="", help="literal key or Blob placeholder; overrides --api-key-env")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parallel", type=int, default=1, help="concurrent requests")
    ap.add_argument("--workers", type=int, default=4, help="checker processes")
    ap.add_argument("--no-think", action="store_true", help="append Qwen's /no_think switch")
    ap.add_argument("--phase", choices=["all", "generate", "check"], default="all")
    ap.add_argument("--with-report", action="store_true", help="append each item's timing report to the prompt")
    ap.add_argument("--use-ref", action="store_true", help="score the reference rewrites instead of a model (self-test)")
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.data)]
    if a.limit:
        items = items[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gen_path = out / "completions.jsonl"
    if a.use_ref:
        done = {it["id"]: {"id": it["id"], "text": "```verilog\n" + it["ref"] + "```"} for it in items}
    else:
        done = {}
        if gen_path.exists():
            done = {r["id"]: r for r in map(json.loads, open(gen_path)) if not r.get("error")}
        if a.phase in ("all", "generate"):
            todo = [it for it in items if it["id"] not in done]
            key = a.api_key or os.environ.get(a.api_key_env, "none")

            def run(it: dict) -> dict:
                t = time.time()
                r = chat(a.base_url, key, a.model, prompt.build(it["naive"], a.no_think, it.get("sequential", False), it.get("latency", 0),
                                      it.get("report", "") if a.with_report else ""), a.max_tokens,
                         None if a.temperature < 0 else a.temperature, it.get("seed", a.seed),   # an item may carry its own seed
                         token_param=a.token_param)
                return {"id": it["id"], "seconds": round(time.time() - t, 1), **r}

            with ThreadPoolExecutor(a.parallel) as ex, open(gen_path, "a") as f:
                for i, r in enumerate(ex.map(run, todo), 1):
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    if not r.get("error"):
                        done[r["id"]] = r
                    print(f"generated {i}/{len(todo)} ({r['seconds']}s)", flush=True)
    if a.phase == "generate":
        return
    pairs = [(it, done[it["id"]]["text"]) for it in items if it["id"] in done]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(score_one, pairs))
    with open(out / "scores.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = summarize(rows)
    summary["model"] = a.model or ("reference" if a.use_ref else "")
    usage = [done[it["id"]].get("usage", {}).get("completion_tokens", 0) for it in items if it["id"] in done]
    summary["mean_completion_tokens"] = round(statistics.fmean(usage), 1) if usage else 0
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
