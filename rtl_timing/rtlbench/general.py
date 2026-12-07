"""General-ability check: does the tuned model still answer ordinary questions as well as the base?

Three public test sets, none related to Verilog, asked with no system prompt:

  mmlu       200 multiple-choice questions spread over all 57 subjects (cais/mmlu, test split)
  gsm8k      the first 200 grade-school maths word problems (openai/gsm8k, test split)
  humaneval  all 164 Python functions to complete, scored by running their unit tests (openai/openai_humaneval)

An answer is scored on its content: a multiple-choice reply that is only the letter counts, and the share of
replies that end in the form the question asked for (`Answer: X`, a code block) is reported separately.

  python -m rtlbench.general --phase build --data data/general.jsonl
  python -m rtlbench.general --phase generate --data data/general.jsonl --out runs/general/base/seed0 \
      --model policy --base-url http://127.0.0.1:8000/v1 --seed 0 --parallel 128
  python -m rtlbench.general --phase score --data data/general.jsonl --out runs/general/base/seed0
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROWS = "https://datasets-server.huggingface.co/rows"
LETTERS = "ABCD"


def rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{ROWS}?{q}", timeout=60) as r:
                return [x["row"] for x in json.loads(r.read())["rows"]]
        except Exception as e:  # noqa: BLE001 - the public endpoint rate-limits; wait and retry
            err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not fetch {dataset} rows at {offset}: {err!r}")


def build(path: str) -> None:
    items = []
    # MMLU's test split is sorted by subject: every 70th row gives 200 questions that reach all 57 subjects.
    for off in range(0, 14000, 70):
        r = rows("cais/mmlu", "all", "test", off, 1)[0]
        q = (f"{r['question'].strip()}\n\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(r["choices"]))
             + "\n\nAnswer with the letter of the correct choice. End your reply with a line of the form `Answer: X`.")
        items.append({"id": f"mmlu-{off}", "suite": "mmlu", "subject": r["subject"], "prompt": q,
                      "answer": LETTERS[r["answer"]]})
    for off in (0, 100):
        for j, r in enumerate(rows("openai/gsm8k", "main", "test", off, 100)):
            q = r["question"].strip() + "\n\nEnd your reply with a line of the form `Answer: N`, where N is the number alone."
            items.append({"id": f"gsm8k-{off + j}", "suite": "gsm8k", "prompt": q,
                          "answer": r["answer"].split("####")[-1].strip().replace(",", "")})
    for off in (0, 100):
        for r in rows("openai/openai_humaneval", "openai_humaneval", "test", off, 100):
            q = ("Complete the Python function below. Reply with the complete function, including its signature "
                 "and any imports it needs, in one ```python code block.\n\n```python\n" + r["prompt"] + "```")
            items.append({"id": r["task_id"].replace("/", "-").lower(), "suite": "humaneval", "prompt": q,
                          "header": r["prompt"], "test": r["test"], "entry_point": r["entry_point"]})
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(dict(collections.Counter(it["suite"] for it in items)))


def last_number(text: str) -> str | None:
    m = re.findall(r"Answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?[\d,]*\.?\d+", text)
    return m[-1].replace(",", "") if m else None


def run_python(item: dict, text: str, timeout: float = 20) -> bool:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if not blocks:
        return False
    code = blocks[-1]
    if f"def {item['entry_point']}" not in code:      # the model wrote only the body: put it under the header
        code = item["header"] + code
    # the header's imports first, in case the answer left them out
    imports = "\n".join(l for l in item["header"].splitlines() if l.startswith(("import ", "from ")))
    program = f"{imports}\n{code}\n\n{item['test']}\n\ncheck({item['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "prog.py").write_text(program)
        try:
            r = subprocess.run([sys.executable, "-I", "prog.py"], cwd=d, capture_output=True, timeout=timeout,
                               env={"PATH": os.environ.get("PATH", "")})
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def mmlu_letter(text: str) -> tuple[str | None, bool]:
    """The chosen letter, and whether the reply ended with the `Answer: X` line it was asked for."""
    m = re.findall(r"Answer:\s*\**\s*\(?([A-D])\b", text)
    if m:
        return m[-1], True
    m = re.fullmatch(r"\(?([A-D])\)?[.:]?(\s.*)?", text.strip().strip("*").strip(), re.S)   # a bare "C" or "C. ..."
    return (m.group(1) if m else None), False


def followed_format(item: dict, text: str) -> bool:
    if item["suite"] == "mmlu":
        return mmlu_letter(text)[1]
    if item["suite"] == "gsm8k":
        return bool(re.search(r"Answer:\s*\**\s*\$?\s*-?[\d,]*\.?\d", text))
    return "```" in text


def correct(item: dict, text: str) -> bool:
    if item["suite"] == "mmlu":
        return mmlu_letter(text)[0] == item["answer"]
    if item["suite"] == "gsm8k":
        got = last_number(text)
        try:
            return got is not None and abs(float(got) - float(item["answer"])) < 1e-6
        except ValueError:
            return False
    return run_python(item, text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["build", "generate", "score"], required=True)
    ap.add_argument("--data", default="data/general.jsonl")
    ap.add_argument("--out", default="")
    ap.add_argument("--model", default="policy")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--parallel", type=int, default=128)
    a = ap.parse_args()
    if a.phase == "build":
        build(a.data)
        return
    items = [json.loads(l) for l in open(a.data)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gen_path = out / "completions.jsonl"
    if a.phase == "generate":
        from .baseline import chat
        done = {json.loads(l)["id"] for l in open(gen_path)} if gen_path.exists() else set()

        def run(it: dict) -> dict:
            t = time.time()
            r = chat(a.base_url, a.api_key, a.model, [{"role": "user", "content": it["prompt"]}], a.max_tokens,
                     a.temperature, a.seed)
            return {"id": it["id"], "seconds": round(time.time() - t, 1), **r}

        with ThreadPoolExecutor(a.parallel) as ex, open(gen_path, "a") as f:
            for r in ex.map(run, [it for it in items if it["id"] not in done]):
                if not r.get("error"):
                    f.write(json.dumps(r) + "\n")
                    f.flush()
        print(f"generated {sum(1 for _ in open(gen_path))}/{len(items)}", flush=True)
        return
    done = {r["id"]: r for r in map(json.loads, open(gen_path))}
    todo = [it for it in items if it["id"] in done]
    with ThreadPoolExecutor(3) as ex:
        ok = list(ex.map(lambda it: correct(it, done[it["id"]]["text"]), todo))
    by, fmt = collections.defaultdict(list), collections.defaultdict(list)
    for it, o in zip(todo, ok):
        by[it["suite"]].append(o)
        fmt[it["suite"]].append(followed_format(it, done[it["id"]]["text"]))
    tokens = [done[it["id"]].get("usage", {}).get("completion_tokens", 0) for it in todo]
    summary = {"items": len(todo), "missing": len(items) - len(todo), "correct": sum(ok) / len(todo),
               "by_suite": {s: {"n": len(v), "correct": sum(v) / len(v), "followed_format": sum(fmt[s]) / len(v)}
                            for s, v in sorted(by.items())},
               "followed_format": sum(map(sum, fmt.values())) / len(todo),
               "no_final_answer": sum(not done[it["id"]]["text"].strip() for it in todo),
               "mean_completion_tokens": round(sum(tokens) / len(tokens), 1)}
    with open(out / "scores.jsonl", "w") as f:
        for it, o in zip(todo, ok):
            f.write(json.dumps({"id": it["id"], "suite": it["suite"], "correct": o}) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
