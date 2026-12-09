"""Sample a model on a task file with plain transformers on one GPU: the generation half of eval.sh.

It needs nothing beyond what the Halo training image ships (torch and transformers), so the eval runs from a
clean checkout with no server to start. It writes the same completions.jsonl as `rtlbench.baseline --phase
generate`, which `rtlbench.baseline --phase check` then scores.

  python -m rtlbench.local_generate --data data/eval_all.jsonl --model <hub id or path> --seed 0 --out <dir>

Answers are sampled in batches, in passes with growing token budgets (--first-cap, twice that, then
--max-tokens): almost every answer ends in the first pass, and the few that do not are continued together,
so one long answer does not hold a whole batch back. Batch sizes follow the GPU memory that is free.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import prompt


def load(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:        # Ministral 3 is a vision-language release; its text tower is reached through this class
        model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16)
    except ValueError:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    return tok, model.to("cuda").eval()


STATIC_CACHE = [True]


def sample(model, tok, rows: list[list[int]], max_new: int, temperature: float) -> list[list[int]]:
    """New tokens for each row of prompt token ids (left-padded here), cut at the end-of-sequence token."""
    import torch
    width = max(map(len, rows))
    ids = torch.full((len(rows), width), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, width - len(r):] = torch.tensor(r)
        mask[i, width - len(r):] = 1
    kw = {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0} if temperature > 0 else {"do_sample": False}
    args = dict(input_ids=ids.to("cuda"), attention_mask=mask.to("cuda"), max_new_tokens=max_new,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, **kw)
    with torch.inference_mode():
        if STATIC_CACHE[0]:
            # A preallocated key-value cache: the default one is re-concatenated at every step, which makes
            # long answers quadratic. Models that do not support it fall back, once and out loud.
            try:
                out = model.generate(**args, cache_implementation="static")
            except torch.OutOfMemoryError:
                raise                   # not a refusal of the cache: the caller retries with a smaller batch
            except Exception as e:  # noqa: BLE001 - any refusal means: use the default cache
                print(f"static cache not usable here ({type(e).__name__}: {str(e)[:120]}); using the default cache", flush=True)
                STATIC_CACHE[0] = False
                out = model.generate(**args)
        else:
            out = model.generate(**args)
    new = []
    for row in out[:, width:].tolist():
        new.append(row[:row.index(tok.eos_token_id) + 1] if tok.eos_token_id in row else row)
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True, help="Hub id or local path of a transformers checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--first-cap", type=int, default=2048, help="token budget of the first pass")
    ap.add_argument("--batch", type=int, default=96, help="largest batch; smaller ones are used when memory asks")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--default-cache", action="store_true", help="do not try the preallocated key-value cache")
    a = ap.parse_args()
    STATIC_CACHE[0] = not a.default_cache
    import torch
    items = [json.loads(l) for l in open(a.data)]
    if a.limit:
        items = items[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tok, model = load(a.model)
    print(f"loaded {a.model} in {time.time() - started:.0f}s", flush=True)
    torch.manual_seed(a.seed)
    prompts = []
    for it in items:
        text = tok.apply_chat_template(prompt.build(it["naive"], False, it.get("sequential", False), it.get("latency", 0)),
                                       tokenize=False, add_generation_prompt=True)
        prompts.append(tok(text, add_special_tokens=False)["input_ids"])
    order = sorted(range(len(items)), key=lambda i: -len(prompts[i]))      # similar lengths share a batch
    answer: dict[int, list[int]] = {i: [] for i in order}
    eos = tok.eos_token_id
    # The key-value cache is what fills the GPU: bytes per token of context, from the text tower's shape.
    cfg = getattr(model.config, "text_config", model.config)
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    per_token = 2 * cfg.num_hidden_layers * getattr(cfg, "num_key_value_heads", cfg.num_attention_heads) * head_dim * 2
    budget = 0.4 * torch.cuda.mem_get_info()[0]          # of the memory free once the model is loaded
    t0 = time.time()
    # Passes with growing token budgets: almost every answer ends in the first, and the few long ones are
    # continued together afterwards, in batches small enough for their longer context.
    caps = sorted({min(c, a.max_tokens) for c in (a.first_cap, 2 * a.first_cap, a.max_tokens)})
    done_at = 0
    for n_pass, cap in enumerate(caps, 1):
        todo = [i for i in order if eos not in answer[i] and len(answer[i]) < cap]
        if not todo:
            break
        longest = max(len(prompts[i]) for i in todo) + cap
        size = max(1, min(a.batch, int(budget // (per_token * longest))))
        b = 0
        while b < len(todo):
            idx = todo[b:b + size]
            tb = time.time()
            try:
                more = sample(model, tok, [prompts[i] + answer[i] for i in idx], cap - done_at, a.temperature)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if size == 1:
                    raise
                size = max(1, size // 2)
                print(f"out of GPU memory at this batch size; continuing with batches of {size}", flush=True)
                continue
            for i, new in zip(idx, more):
                answer[i] = answer[i] + new
            b += len(idx)
            steps = max(len(m) for m in more)
            torch.cuda.empty_cache()
            print(f"pass {n_pass} (to {cap} tokens) {b}/{len(todo)} ({time.time() - t0:.0f}s; batch {len(idx)}, "
                  f"{steps} steps, {1000 * (time.time() - tb) / max(steps, 1):.0f} ms per step)", flush=True)
        done_at = cap
    with open(out / "completions.jsonl", "w") as f:
        for i, it in enumerate(items):
            ids = answer[i]
            done = eos in ids
            f.write(json.dumps({"id": it["id"], "text": tok.decode(ids, skip_special_tokens=True), "reasoning": "",
                                "usage": {"prompt_tokens": len(prompts[i]), "completion_tokens": len(ids)},
                                "finish": "stop" if done else "length"}) + "\n")
    total = sum(len(v) for v in answer.values())
    print(f"generated {len(items)} answers, {total} tokens, in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
