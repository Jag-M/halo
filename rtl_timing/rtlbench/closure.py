"""Closing a violated clock target: a second reading of recorded answers.

Each task gets a required clock period that its original module cannot meet, so the original has negative
slack. An answer closes timing when it is proven equivalent and its critical-path delay fits in that period.
The model is never told the period; this only re-reads delays the checker already measured.

  python -m rtlbench.closure --data data/blind.jsonl --runs runs/eval-modal-blind/m4/seed0,runs/eval-modal-blind/m4/seed1

Targets: a period 10%, 25% or 40% shorter than the original's critical-path delay, and a period 5% above
the delay of the task's hidden reference rewrite.
"""
from __future__ import annotations

import argparse
import json

TARGETS = [
    ("tight10", "10% tighter than the original achieves", lambda t: 0.90 * t["naive_delay"]),
    ("tight25", "25% tighter than the original achieves", lambda t: 0.75 * t["naive_delay"]),
    ("tight40", "40% tighter than the original achieves", lambda t: 0.60 * t["naive_delay"]),
    ("ref5", "within 5% of the reference rewrite", lambda t: 1.05 * t["ref_delay"]),
]


def load(path: str) -> dict:
    return {json.loads(l)["id"]: json.loads(l) for l in open(path)}


def closes(score: dict, period: float) -> bool:
    return score["status"] == "ok" and score.get("delay_ps") is not None and score["delay_ps"] <= period


def rates(tasks: dict, runs: list[dict]) -> dict:
    """Share of tasks closed, per target, averaged over the runs (one scores dict per seed)."""
    out = {}
    for key, _, period in TARGETS:
        per_run = [sum(closes(s[i], period(t)) for i, t in tasks.items()) / len(tasks) for s in runs]
        out[key] = sum(per_run) / len(per_run)
    return out


def reference_rates(tasks: dict) -> dict:
    return {key: sum(t["ref_delay"] <= period(t) for t in tasks.values()) / len(tasks) for key, _, period in TARGETS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True, help="comma-separated run directories holding scores.jsonl")
    a = ap.parse_args()
    tasks = load(a.data)
    r = rates(tasks, [load(d + "/scores.jsonl") for d in a.runs.split(",")])
    ref = reference_rates(tasks)
    for key, label, _ in TARGETS:
        print(f"{label:42} closed {100 * r[key]:5.1f}%   (reference rewrite: {100 * ref[key]:.0f}%)")


if __name__ == "__main__":
    main()
