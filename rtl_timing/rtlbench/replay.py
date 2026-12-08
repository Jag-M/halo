"""Replay rows: the base model's own answers to ordinary questions, mixed into a training file so that what
the model learns for the timing task (a short `Approach:` line, then code) stays tied to that task and its
general behaviour is left as it was.

The prompts are first messages of English conversations in OpenAssistant/oasst1 (Apache-2.0), written by
people. Only the prompts are used: every answer is sampled from the base model itself, with no system prompt.
None of them is a question of the general-ability check (rtlbench.general).

  python -m rtlbench.replay --phase prompts --out data/replay_prompts.jsonl --n 400
  # sample the base model on that file: python -m rtlbench.general --phase generate --data data/replay_prompts.jsonl ...
  python -m rtlbench.replay --phase rows --prompts data/replay_prompts.jsonl --answers runs/replay/mbase/completions.jsonl \
      --base data/m1/sft_written.jsonl --out data/m2/sft_written.jsonl
"""
from __future__ import annotations

import argparse
import ast
import json

from .general import rows


def toxicity(r: dict) -> float:
    d = r.get("detoxify")
    if isinstance(d, str):
        try:
            d = ast.literal_eval(d)
        except (ValueError, SyntaxError):
            return 1.0
    return float((d or {}).get("toxicity", 1.0)) if isinstance(d, dict) else 1.0


def prompts(out: str, n: int, start: int) -> None:
    kept, seen, off = [], set(), start
    while len(kept) < n and off < 84000:
        for r in rows("OpenAssistant/oasst1", "default", "train", off, 100):
            text = (r.get("text") or "").strip()
            if (r.get("role") == "prompter" and str(r.get("parent_id")) == "None" and r.get("lang") == "en"
                    and str(r.get("deleted")) == "False" and str(r.get("review_result")) == "True"
                    and 20 <= len(text) <= 1500 and toxicity(r) < 0.05 and text not in seen
                    and "verilog" not in text.lower()):
                seen.add(text)
                kept.append({"id": "oasst-" + r["message_id"], "suite": "general", "prompt": text})
        off += 100
    kept = kept[:n]
    with open(out, "w") as f:
        for it in kept:
            f.write(json.dumps(it) + "\n")
    print(f"{len(kept)} prompts from rows {start} to {off}")


def build_rows(prompt_path: str, answers: str, base: str, out: str, max_chars: int) -> None:
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(prompt_path)}
    kept = dropped = 0
    with open(out, "w") as f:
        n_base = 0
        for line in open(base):
            f.write(line if line.endswith("\n") else line + "\n")
            n_base += 1
        for line in open(answers):
            a = json.loads(line)
            text = (a.get("text") or "").strip()
            if a["id"] not in qs or a.get("finish") != "stop" or not text or len(text) > max_chars:
                dropped += 1
                continue
            # the same columns as the timing rows, or the loader refuses the file
            f.write(json.dumps({"messages": [{"role": "user", "content": qs[a["id"]]["prompt"]},
                                             {"role": "assistant", "content": text}],
                                "task_id": a["id"], "family": "general", "source": "base model's own answer"}) + "\n")
            kept += 1
    print(json.dumps({"timing_rows": n_base, "replay_rows": kept, "replay_dropped": dropped}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["prompts", "rows"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--start", type=int, default=0, help="first oasst1 row to read")
    ap.add_argument("--prompts", default="data/replay_prompts.jsonl")
    ap.add_argument("--answers", default="")
    ap.add_argument("--base", default="", help="the timing training file the replay rows are added to")
    ap.add_argument("--max-chars", type=int, default=6000, help="drop answers longer than this")
    a = ap.parse_args()
    if a.phase == "prompts":
        prompts(a.out, a.n, a.start)
    else:
        build_rows(a.prompts, a.answers, a.base, a.out, a.max_chars)


if __name__ == "__main__":
    main()
