"""Generate benchmark items: prove naive == reference, measure both, keep the ones with headroom.

  python -m rtlbench.generate --n 200 --seed 1 --out data/eval.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor

from . import checker, families


def build(args: tuple[int, int, str | None]) -> dict:
    seed, i, family = args
    rng = random.Random(f"{seed}:{i}")
    name = family or rng.choice(sorted(families.FAMILIES))
    item = families.FAMILIES[name](rng)
    rec = {"id": f"s{seed}-{i:05d}", "family": item.family, "top": item.top, "params": item.params,
           "sequential": item.sequential, "latency": item.latency, "naive": item.naive, "ref": item.ref}
    g = checker.synth_timing(item.naive, item.top)
    if g.status != "ok":
        return {**rec, "keep": False, "why": f"naive failed synthesis: {g.detail[:200]}"}
    r = checker.check(item.naive, item.ref, item.top, prove_timeout=180 if item.sequential else 45,
                      want_counterexample=False, sequential=item.sequential, latency=item.latency)
    if r.status != "ok":
        return {**rec, "keep": False, "why": f"reference rejected: {r.status}: {r.detail[:200]}"}
    rec.update(naive_delay=g.delay_ps, naive_area=g.area, ref_delay=r.delay_ps, ref_area=r.area)
    gain = (g.delay_ps - r.delay_ps) / g.delay_ps if g.delay_ps else 0.0
    rec["headroom"] = round(gain, 4)
    return {**rec, "keep": True, "why": ""}


def structure_key(rec: dict) -> str:
    """Identity of an item up to renaming: two items with the same key are the same circuit."""
    return rec["family"] + "|" + json.dumps(rec["params"], sort_keys=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="items to keep")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default="", help="comma-separated subset; default all")
    ap.add_argument("--min-headroom", type=float, default=0.10)
    ap.add_argument("--survey", action="store_true", help="keep everything, to see which families have headroom")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--exclude", default="", help="comma-separated jsonl files whose structures must not reappear (train/eval split)")
    a = ap.parse_args()
    fams = [f for f in a.families.split(",") if f] or (sorted(families.FAMILIES) if a.survey else families.HEADROOM)
    exclude = set()
    for path in filter(None, a.exclude.split(",")):
        exclude |= {structure_key(json.loads(l)) for l in open(path)}
    kept, tried, dropped, seen = [], 0, {}, set()
    out_f = open(a.out, "w")
    with ProcessPoolExecutor(a.workers) as ex:
        while len(kept) < a.n and tried < a.n * 20:
            batch = [(a.seed, tried + j, fams[(tried + j) % len(fams)]) for j in range(a.workers * 4)]
            tried += len(batch)
            for rec in ex.map(build, batch):
                ok = rec.pop("keep")
                why = rec.pop("why")
                if not ok:
                    dropped[rec["family"] + ": " + why.split(":")[0]] = dropped.get(rec["family"] + ": " + why.split(":")[0], 0) + 1
                    if a.survey:
                        print("DROP", rec["id"], rec["family"], why, file=sys.stderr)
                    continue
                if not a.survey and rec["headroom"] < a.min_headroom:
                    dropped[rec["family"] + ": low headroom"] = dropped.get(rec["family"] + ": low headroom", 0) + 1
                    continue
                key = structure_key(rec)
                if not a.survey and (key in seen or key in exclude):
                    dropped[rec["family"] + ": duplicate structure"] = dropped.get(rec["family"] + ": duplicate structure", 0) + 1
                    continue
                seen.add(key)
                if len(kept) < a.n:
                    kept.append(rec)
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
            print(f"tried {tried}, kept {len(kept)}", file=sys.stderr)
    out_f.close()
    print(json.dumps({"kept": len(kept), "tried": tried, "dropped": dropped}, indent=1))


if __name__ == "__main__":
    main()
