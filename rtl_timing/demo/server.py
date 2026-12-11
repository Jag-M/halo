"""The demo's server: static pages plus a live check of a rewrite. Standard library only.

  python demo/server.py [PORT]          # from the project folder; PORT defaults to 7860

POST /api/check with {"original": ..., "rewrite": ..., "latency": 0} runs the same checker as the
benchmark: screen, lint, formal equivalence proof, then synthesis timing of both modules.
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent)]      # rtlbench sits beside this file in the Space, one level up in the repository
from rtlbench import checker, prompt  # noqa: E402

STATIC = ROOT / "static"
MAX_BODY = 60_000                 # bytes; a module of a few hundred lines
SLOTS = threading.Semaphore(2)    # proofs at once: the free CPU tier has two cores

WHAT = {
    "ok": "Proven equivalent.",
    "not_equivalent": "Not equivalent: the proof found inputs on which the two modules differ.",
    "unproven": "The proof did not finish in the time allowed, so equivalence is not established.",
    "timeout": "A tool ran out of time.",
    "screen": "Rejected before the proof: the rewrite uses a construct the benchmark does not allow.",
    "forbidden": "Rejected before the proof: the rewrite uses a construct the benchmark does not allow.",
    "lint": "The rewrite does not compile.",
    "elaborate": "The rewrite does not elaborate to a netlist.",
    "interface": "The rewrite's ports differ from the original's.",
    "synth": "Synthesis of the rewrite failed.",
    "no_code": "No Verilog module was found in the rewrite.",
}


def run_check(body: dict) -> dict:
    original = str(body.get("original", ""))
    rewrite = prompt.extract(str(body.get("rewrite", ""))) or ""
    latency = max(0, min(4, int(body.get("latency") or 0)))
    m = re.search(r"\bmodule\s+([A-Za-z_]\w*)", checker.strip_comments(original))
    if not m:
        return {"status": "input", "message": "No module was found in the original."}
    if not rewrite:
        return {"status": "no_code", "message": WHAT["no_code"]}
    top = m.group(1)
    sequential = bool(re.search(r"\bposedge\b", checker.strip_comments(original)))
    started = time.time()
    base = checker.synth_timing(original, top, timeout=120)
    if base.status != "ok":
        return {"status": "input", "message": "The original module did not synthesize: " + base.detail[:300]}
    res = checker.check(original, rewrite, top, prove_timeout=60, sequential=sequential, latency=latency)
    out = {"status": res.status, "message": WHAT.get(res.status, res.status), "detail": res.detail[:600],
           "top": top, "sequential": sequential, "latency": latency, "seconds": round(time.time() - started, 1),
           "original_delay_ps": base.delay_ps, "original_area": base.area,
           "rewrite_delay_ps": res.delay_ps, "rewrite_area": res.area,
           "counterexample": "\n".join(l for l in (res.counterexample or "").splitlines()
                                       if l.strip() and not l.startswith("Import "))[:600]}
    try:
        period = float(body.get("period_ps") or 0)
    except (TypeError, ValueError):
        period = 0.0
    if period > 0:       # a clock period to meet: slack of each module's critical path against it
        out["period_ps"] = period
        out["original_slack_ps"] = round(period - base.delay_ps, 1)
        if res.delay_ps is not None:
            out["rewrite_slack_ps"] = round(period - res.delay_ps, 1)
        out["closes"] = res.status == "ok" and res.delay_ps is not None and res.delay_ps <= period
    if res.status == "ok" and res.delay_ps and base.delay_ps:
        gain = (base.delay_ps - res.delay_ps) / base.delay_ps
        out["speedup"] = round(base.delay_ps / res.delay_ps, 3)
        out["faster"] = gain >= 0.02
        out["message"] = ("Proven equivalent and faster." if gain >= 0.02 else
                          "Proven equivalent, but not at least 2% faster.")
    return out


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(STATIC), **kw)

    def log_message(self, fmt, *args):      # one short line per request, no client addresses
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-cache")      # the page and its data change together; always revalidate
        super().end_headers()

    def _json(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/health":      # tells the page that the checker is behind it
            return self._json(200, {"status": "ok"})
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/check":
            return self._json(404, {"status": "input", "message": "Not found."})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BODY:
            return self._json(413, {"status": "input", "message": "The two modules together are too large for this demo."})
        try:
            body = json.loads(self.rfile.read(n))
        except ValueError:
            return self._json(400, {"status": "input", "message": "The request was not valid JSON."})
        if not SLOTS.acquire(timeout=90):
            return self._json(503, {"status": "busy", "message": "The checker is busy. Try again in a minute."})
        try:
            self._json(200, run_check(body))
        except Exception as e:  # noqa: BLE001 - report, do not take the server down
            self._json(500, {"status": "error", "message": f"The checker failed: {type(e).__name__}"})
        finally:
            SLOTS.release()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 7860
    print(f"serving {STATIC} on port {port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
