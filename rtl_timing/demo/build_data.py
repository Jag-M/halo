"""Build the demo's data from recorded runs: demo/static/data.json (headline numbers, the run table, per-family
rates, the task index) and one file per eval task under demo/static/items/ (the slow module and the base and
tuned models' seed-0 answers with their proof and timing results).

  python demo/build_data.py        # from the project folder
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(ROOT))
from rtlbench import closure  # noqa: E402


def load(path):
    return {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / path)}


def rate(scores, ids):
    return sum(bool(scores[i].get("improved")) for i in ids) / len(ids)


def main():
    ev = load("data/eval_all.jsonl")
    dev = load("data/dev.jsonl")
    seeds = {
        "base": ["runs/eval-modal-m1/mbase/seed0", "runs/eval-modal-m1c/mbase/seed1", "runs/eval-modal-m1c/mbase/seed2"],
        "m1": ["runs/eval-modal-m1/m1/seed0", "runs/eval-modal-m1c/m1/seed1", "runs/eval-modal-m1c/m1/seed2"],
        "m2": [f"runs/eval-modal-m2/m2/seed{s}" for s in (0, 1, 2)],
        "m3": [f"runs/eval-modal-m3/m3/seed{s}" for s in (0, 1, 2)],
        "m4": [f"runs/eval-modal-m4/m4/seed{s}" for s in (0, 1, 2)],
        "m5": [f"runs/eval-modal-m5/m5/seed{s}" for s in (0, 1, 2)],
    }
    TUNED = "m5"                         # the released model
    # development-set answers of the base and of M5 come from the run that also scored the second blind set
    dev_runs = {"base": [f"runs/eval-modal-blind2/mbase/seed{s}" for s in (0, 1, 2)],
                "m5": [f"runs/eval-modal-blind2/m5/seed{s}" for s in (0, 1, 2)]}
    S = {k: [load(p + "/scores.jsonl") for p in v] for k, v in seeds.items()}
    general = {}
    for k, name in (("base", "mbase"), ("m1", "m1"), ("m2", "m2"), ("m3", "m3"), ("m4", "m4"), ("m5", "m5")):
        g = [json.load(open(ROOT / f"runs/general-m/{name}/seed{s}/summary.json"))["correct"] for s in (0, 1, 2)]
        general[k] = sum(g) / 3
    labels = {"base": "Base", "m1": "M1: teacher's proven designs", "m2": "M2: plus replay rows",
              "m3": "M3: plus self-training round 1", "m4": "M4: plus self-training round 2",
              "m5": "M5: plus a second replay set"}
    rows_in = {"base": None, "m1": 1682, "m2": 1969, "m3": 2982, "m4": 3482, "m5": 3854}
    runs = []
    for k in seeds:
        e = [rate(s, ev) for s in S[k]]
        D = [load(p + "/scores.jsonl") for p in dev_runs[k]] if k in dev_runs else S[k]
        d = [rate(s, dev) for s in D if all(i in s for i in dev)]         # seed 0 of M1 has no dev run
        runs.append({"key": k, "label": labels[k], "short": labels[k].split(":")[0], "rows": rows_in[k],
                     "eval": round(100 * sum(e) / len(e), 1), "eval_seeds": [round(100 * x, 1) for x in e],
                     "dev": round(100 * sum(d) / len(d), 1), "dev_seeds": len(d), "general": round(100 * general[k], 1)})
    fams = collections.defaultdict(lambda: {"n": 0, "base": 0, "tuned": 0})
    for i, t in ev.items():
        f = fams[t["family"]]
        f["n"] += 1
        f["base"] += sum(bool(s[i].get("improved")) for s in S["base"])
        f["tuned"] += sum(bool(s[i].get("improved")) for s in S[TUNED])
    families = [{"family": k, "tier": "sequential" if k in ("fir", "mac", "pipeline", "retime") else "combinational",
                 "n": v["n"], "base": round(100 * v["base"] / (3 * v["n"]), 1), "tuned": round(100 * v["tuned"] / (3 * v["n"]), 1)}
                for k, v in fams.items()]
    families.sort(key=lambda r: -r["tuned"])
    seq = [i for i in ev if ev[i].get("sequential")]
    comb = [i for i in ev if not ev[i].get("sequential")]
    tiers = {t: {"base": round(100 * sum(rate(s, ids) for s in S["base"]) / 3, 1), "tuned": round(100 * sum(rate(s, ids) for s in S[TUNED]) / 3, 1), "n": len(ids)}
             for t, ids in (("combinational", comb), ("sequential", seq))}
    base_c, tuned_c = load(seeds["base"][0] + "/completions.jsonl"), load(seeds[TUNED][0] + "/completions.jsonl")
    base_s, tuned_s = S["base"][0], S[TUNED][0]
    (OUT / "items").mkdir(parents=True, exist_ok=True)
    index = []

    def answer(c, s):
        return {"text": c["text"], "status": s["status"], "proven_faster": bool(s.get("improved")),
                "delay_ps": s.get("delay_ps"), "area": s.get("area"), "detail": (s.get("detail") or "")[:300],
                "tokens": c.get("usage", {}).get("completion_tokens")}
    for i, t in ev.items():
        item = {"id": i, "family": t["family"], "sequential": bool(t.get("sequential")), "latency": t.get("latency", 0),
                "params": t["params"], "top": t["top"], "naive": t["naive"], "naive_delay": t["naive_delay"],
                "naive_area": t["naive_area"], "ref_delay": t["ref_delay"],
                "base": answer(base_c[i], base_s[i]), "tuned": answer(tuned_c[i], tuned_s[i])}
        (OUT / "items" / f"{i}.json").write_text(json.dumps(item))
        index.append({"id": i, "family": t["family"], "top": t["top"], "base": bool(base_s[i].get("improved")),
                      "tuned": bool(tuned_s[i].get("improved")),
                      "speedup": round(t["naive_delay"] / tuned_s[i]["delay_ps"], 2) if tuned_s[i].get("improved") else None})
    blind = load("data/blind2.jsonl")      # the second blind set: generated after M5 and used for no decision
    bl = {k: [load(f"runs/eval-modal-blind2/{n}/seed{x}/scores.jsonl") for x in (0, 1, 2)] for k, n in (("base", "mbase"), ("tuned", TUNED))}
    blind_rate = {k: round(100 * sum(rate(sc, blind) for sc in v) / 3, 1) for k, v in bl.items()}
    # the same answers read against a clock target the original misses
    clos = {"targets": [{"key": k, "label": lab} for k, lab, _ in closure.TARGETS], "sets": {}}
    for name, tasks_, base_runs, tuned_runs in (("blind", blind, bl["base"], bl["tuned"]), ("eval", ev, S["base"], S[TUNED])):
        b, t, r = closure.rates(tasks_, base_runs), closure.rates(tasks_, tuned_runs), closure.reference_rates(tasks_)
        clos["sets"][name] = {"n": len(tasks_), "rows": [{"key": k, "base": round(100 * b[k], 1), "tuned": round(100 * t[k], 1),
                                                           "reference": round(100 * r[k], 1)} for k, _, _ in closure.TARGETS]}
    data = {"closure": clos, "headline": {"base": runs[0]["eval"], "tuned": runs[-1]["eval"], "items": len(ev), "dev": runs[-1]["dev"], "dev_items": len(dev),
                         "blind_base": blind_rate["base"], "blind_tuned": blind_rate["tuned"], "blind_items": len(blind),
                         "closure_base": clos["sets"]["blind"]["rows"][0]["base"], "closure_tuned": clos["sets"]["blind"]["rows"][0]["tuned"],
                         "general_base": runs[0]["general"], "general_tuned": runs[-1]["general"]},
            "runs": runs, "families": families, "tiers": tiers, "index": index}
    (OUT / "data.json").write_text(json.dumps(data))
    print(json.dumps(data["headline"]), len(index), "items;", [(r["short"], r["eval"], r["dev"], r["general"]) for r in runs])
    print([(f["family"], f["base"], f["tuned"]) for f in families])


if __name__ == "__main__":
    main()
