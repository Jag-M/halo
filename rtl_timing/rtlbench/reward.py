"""Reference-free reward for unsupervised RL, with an archive that pays for new designs.

The reward never looks at a reference answer:

    0                         unless the rewrite is proven equivalent AND faster than the original
    speed  = log2(original delay / new delay)          capped at 3 (an 8x speedup)
    area   = penalty once area exceeds 1.5x the original
    novel  = bonus when the synthesized circuit is one the archive has not seen for this task,
             shared between identical finds inside one group of samples
    record = bonus for beating the fastest proven design known so far for this task
    tokens = small charge per 1,000 completion tokens, so short answers win ties

GRPO compares samples of the same task with each other, so the scale across tasks does not matter.
The archive is the memory between rounds: every distinct proven design per task, fastest first.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

W_NOVEL = 0.25
W_RECORD = 0.5
TOKEN_PRICE = 0.01       # per 1,000 completion tokens (reasoning included), charged only on a winning sample
MIN_GAIN = 0.02          # a rewrite must be at least 2% faster to count


def signature(row: dict) -> str | None:
    """Identity of a proven design: what it synthesizes to. Two texts with one netlist are one design."""
    if row.get("status") != "ok" or row.get("delay_ps") is None:
        return None
    return f"{row.get('gates')}/{row['delay_ps']:.1f}/{(row.get('area') or 0):.1f}"


class Archive:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.tasks: dict[str, list[dict]] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def best(self, task_id: str) -> dict | None:
        entries = self.tasks.get(task_id) or []
        return min(entries, key=lambda e: e["delay_ps"]) if entries else None

    def has(self, task_id: str, sig: str) -> bool:
        return any(e["sig"] == sig for e in self.tasks.get(task_id, []))

    def add(self, task_id: str, row: dict, source: str) -> bool:
        sig = signature(row)
        if sig is None or self.has(task_id, sig):
            return False
        self.tasks.setdefault(task_id, []).append(
            {"sig": sig, "delay_ps": row["delay_ps"], "area": row.get("area"), "gates": row.get("gates"),
             "code": row.get("code", ""), "source": source})
        return True

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.tasks))

    def stats(self) -> dict:
        n = [len(v) for v in self.tasks.values()]
        return {"tasks_with_designs": len(n), "designs": sum(n), "mean_per_task": round(sum(n) / len(n), 2) if n else 0}


def group_rewards(task: dict, rows: list[dict], archive: Archive) -> list[dict]:
    """Rewards for all samples of one task, scored against the archive as it stood before this group."""
    naive = task["naive_delay"]
    best = archive.best(task["id"])
    best_delay = best["delay_ps"] if best else naive
    sigs = [signature(r) for r in rows]
    counts = Counter(s for s in sigs if s)
    out = []
    for r, sig in zip(rows, sigs):
        parts = {"speed": 0.0, "area": 0.0, "novel": 0.0, "record": 0.0, "tokens": 0.0}
        d = r.get("delay_ps")
        if sig and d and d < (1 - MIN_GAIN) * naive:
            parts["speed"] = min(3.0, math.log2(naive / d))
            if r.get("area") and task.get("naive_area"):
                over = r["area"] / (1.5 * task["naive_area"])
                if over > 1:
                    parts["area"] = -0.3 * math.log2(over)
            if not archive.has(task["id"], sig):
                parts["novel"] = W_NOVEL / counts[sig]
            if d < (1 - MIN_GAIN) * best_delay:
                parts["record"] = W_RECORD * math.log2(best_delay / d)
            parts["tokens"] = -TOKEN_PRICE * (r.get("tokens") or 0) / 1000
        out.append({"reward": round(max(0.0, sum(parts.values())), 4), "parts": parts, "sig": sig})
    return out
