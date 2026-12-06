"""Checker: is a rewritten module provably equivalent, and how fast is it?

Pipeline for a candidate against a gold (original) module:
  1. screen    reject includes, system tasks, attributes (cheap text check)
  2. lint      must compile under Icarus Verilog (a second, stricter front end)
  3. elaborate Yosys: same top name and ports, no state, no loops, no black boxes
  4. prove     miter of gold vs candidate, proven constant-0 with ABC (&cec)
  5. time      Yosys synth + ABC mapping to Sky130 hd, delay from ABC `stime`

Undefined values are forced to 0 in both the proof and the synthesis flow, so a
candidate cannot use `x` to pass the proof and then get a faster circuit.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import tools

ABC_SCRIPT = """strash
&get -n
&fraig -x
&put
scorr
dc2
dretime
strash
&get -n
&dch -f
&nf {D}
&put
buffer -N 8
upsize {D}
dnsize {D}
stime -p
"""

PREP = "proc; setundef -zero; setundef -undriven -zero; flatten; opt_clean"

ALLOWED_SYSTEM = {"$signed", "$unsigned", "$clog2", "$bits"}
FLOP_CELLS = re.compile(r"^\$(dff|sdff|dffe|sdffe|sdffce)$")
STATE_CELLS = re.compile(r"^\$(_?S?R?_?D?FF|dff|adff|sdff|dffe|dffsr|ff|dlatch|sr|memwr|mem$|mem_v2$|fsm|_DLATCH|_DFF|_SR|_FF|anyseq|anyconst|allseq|allconst|assert|assume|cover|tribuf|print|check|specify)", re.I)


@dataclass
class Result:
    status: str                      # ok | screen | lint | elaborate | interface | forbidden | not_equivalent | unproven | synth | timeout
    detail: str = ""
    equivalent: bool = False
    delay_ps: float | None = None
    area: float | None = None
    gates: int | None = None
    counterexample: str = ""
    timings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def screen(src: str, sequential: bool = False) -> str | None:
    """Text-level rejections. Returns a reason, or None if clean."""
    if len(src) > 200_000:
        return "source too long"
    body = strip_comments(src)
    for m in re.finditer(r"`\s*(\w+)", body):
        if m.group(1) not in ("default_nettype", "timescale"):
            return f"compiler directive `{m.group(1)} is not allowed"
    for m in re.finditer(r"\$\w+", body):
        if m.group(0) not in ALLOWED_SYSTEM:
            return f"system task {m.group(0)} is not allowed"
    if "(*" in re.sub(r"@\s*\(\s*\*\s*\)", "@*", body):
        return "attributes (* ... *) are not allowed"
    banned = ["initial", "specify", "primitive", "negedge", "force", "release", "deassign"]
    if not sequential:
        banned.append("posedge")
    for kw in banned:
        if re.search(rf"\b{kw}\b", body):
            return f"keyword '{kw}' is not allowed here"
    return None


def _elaborate(src: str, top: str, wd: Path, tag: str) -> tuple[dict | None, str]:
    """Elaborate with Yosys. Returns (info, error)."""
    (wd / f"{tag}.v").write_text(src)
    script = (f"read_verilog -sv {tag}.v; hierarchy -check -top {top}; {PREP}; "
              f"check -assert; write_json {tag}.json")
    rc, out = tools.yosys(script, wd, 60)
    if rc != 0:
        err = [l for l in out.splitlines() if "ERROR" in l or "Warning" in l]
        return None, ("\n".join(err[-3:]) or out[-400:])
    mod = json.loads((wd / f"{tag}.json").read_text())["modules"]
    if top not in mod:
        return None, f"no module named {top}"
    m = mod[top]
    ports = {n: (p["direction"], len(p["bits"]), bool(p.get("signed", 0)))
             for n, p in m["ports"].items()}
    cells = sorted({c["type"] for c in m["cells"].values()})
    flops = [c for c in m["cells"].values() if FLOP_CELLS.match(c["type"])]
    inits = [n for n, w in m.get("netnames", {}).items() if "init" in w.get("attributes", {})]
    return {"ports": ports, "cells": cells, "flops": flops, "inits": inits,
            "port_bits": {n: p["bits"] for n, p in m["ports"].items()}}, ""


def _flop_problem(info: dict, clk: str) -> str | None:
    """Sequential rule: every register is a plain posedge flop on the one clock, with no initial value."""
    if info["inits"]:
        return f"register initial values are not allowed (use the reset): {info['inits'][:3]}"
    clk_bits = info["port_bits"].get(clk)
    for c in info["flops"]:
        if c["connections"].get("CLK") != clk_bits:
            return f"a register is clocked by something other than {clk}"
        pol = c["parameters"].get("CLK_POLARITY", "1")
        if str(pol).lstrip("0") != "1":
            return "registers must trigger on the rising clock edge"
    return None


def _iverilog_lint(src: str, top: str, wd: Path) -> str:
    (wd / "lint.v").write_text(src)
    rc, out = tools.run([str(tools.BIN / "iverilog"), "-g2012", "-Wall", "-t", "null",
                         "-s", top, "lint.v"], wd, 30)
    if rc != 0:
        return "\n".join(out.splitlines()[:4])
    return ""


def _prove(top: str, wd: Path, timeout: float) -> tuple[str, str]:
    """Returns (verdict, detail): verdict in equivalent | different | unknown."""
    aig = wd / "miter.aig"
    aig.unlink(missing_ok=True)
    script = (
        f"read_verilog -sv gold.v; hierarchy -check -top {top}; {PREP}; rename {top} gold; design -stash g; "
        f"read_verilog -sv cand.v; hierarchy -check -top {top}; {PREP}; rename {top} gate; design -stash c; "
        "design -copy-from g -as gold gold; design -copy-from c -as gate gate; "
        "miter -equiv -flatten gold gate miter; hierarchy -top miter; "
        "synth -top miter -noabc; aigmap; write_aiger -symbols miter.aig")
    rc, out = tools.yosys(script, wd, 120)
    if rc != 0 or not aig.exists():
        return "unknown", "miter construction failed: " + out[-300:]
    try:
        rc, out = tools.run([tools.ABC, "-c", "read_aiger miter.aig; strash; &get; &cec -m"], wd, timeout)
    except tools.ToolTimeout:
        return "unknown", f"proof timed out after {timeout:.0f}s"
    if "Networks are equivalent" in out:
        return "equivalent", ""
    if "NOT EQUIVALENT" in out:
        return "different", ""
    return "unknown", out[-300:]


def _seq_wrapper(top: str, ports: dict, clk: str, rst: str, latency: int) -> str:
    """Miter for clocked designs: reset both, then compare outputs, the gold delayed by `latency` cycles.

    Cycle 0 asserts reset. With latency 0 the reset input stays free afterwards; with added latency it is
    asserted only in cycle 0. Outputs are compared from cycle latency+1 on.
    """
    ins = [(n, w) for n, (d, w, _) in ports.items() if d == "input" and n not in (clk, rst)]
    outs = [(n, w) for n, (d, w, _) in ports.items() if d == "output"]
    aw = max(1, (latency + 1).bit_length())
    decl = [f"input wire {clk}", f"input wire {rst}"] + [f"input wire [{w - 1}:0] {n}" for n, w in ins]
    lines = [f"module seqmiter ({', '.join(decl)}, output wire trigger);",
             f"  reg [{aw - 1}:0] age__;",
             f"  always @(posedge {clk}) if (age__ != {aw}'d{latency + 1}) age__ <= age__ + {aw}'d1;",
             f"  wire rst__ = (age__ == {aw}'d0)" + (f" | {rst};" if latency == 0 else ";")]
    conn = ", ".join([f".{clk}({clk})", f".{rst}(rst__)"] + [f".{n}({n})" for n, _ in ins])
    for n, w in outs:
        lines.append(f"  wire [{w - 1}:0] g__{n}, c__{n};")
    lines.append(f"  gold g__u ({conn}, " + ", ".join(f".{n}(g__{n})" for n, _ in outs) + ");")
    lines.append(f"  gate c__u ({conn}, " + ", ".join(f".{n}(c__{n})" for n, _ in outs) + ");")
    diffs = []
    for n, w in outs:
        cur = f"g__{n}"
        for k in range(latency):
            lines.append(f"  reg [{w - 1}:0] gd{k}__{n};")
            lines.append(f"  always @(posedge {clk}) gd{k}__{n} <= {cur};")
            cur = f"gd{k}__{n}"
        diffs.append(f"({cur} != c__{n})")
    lines.append(f"  assign trigger = (age__ == {aw}'d{latency + 1}) & ({' | '.join(diffs)});")
    lines.append("endmodule")
    return "\n".join(lines) + "\n"


def _prove_seq(top: str, wd: Path, ports: dict, clk: str, rst: str, latency: int,
               timeout: float) -> tuple[str, str]:
    """Sequential equivalence from reset. Returns (equivalent | different | unknown, detail)."""
    aig = wd / "miter.aig"
    aig.unlink(missing_ok=True)
    (wd / "wrap.v").write_text(_seq_wrapper(top, ports, clk, rst, latency))
    script = (
        f"read_verilog -sv gold.v; hierarchy -check -top {top}; {PREP}; rename {top} gold; design -stash g; "
        f"read_verilog -sv cand.v; hierarchy -check -top {top}; {PREP}; rename {top} gate; design -stash c; "
        "design -copy-from g -as gold gold; design -copy-from c -as gate gate; "
        "read_verilog -sv wrap.v; hierarchy -check -top seqmiter; proc; flatten; opt_clean; "
        "synth -top seqmiter -noabc; async2sync; dffunmap; setundef -init -zero; aigmap; "
        "write_aiger -zinit -symbols miter.aig")
    rc, out = tools.yosys(script, wd, 180)
    if rc != 0 or not aig.exists():
        return "unknown", "miter construction failed: " + out[-300:]
    # 1. cheap bug hunt
    try:
        rc, out = tools.run([tools.ABC, "-c", "read_aiger miter.aig; bmc3 -F 60 -T 20"], wd, 40)
        m = re.search(r"asserted in frame (\d+)", out)
        if m:
            return "different", f"outputs differ {m.group(1)} cycles after reset"
    except tools.ToolTimeout:
        pass
    # 2. unbounded proof: single engines first (k-induction settles feed-forward designs quickly),
    #    the many-process portfolio only when RTLBENCH_PORTFOLIO=1 (it needs a lot of cores)
    stages = [(["-e", "kind"], timeout * 0.4), (["-e", "ic3"], timeout * 0.6)]
    if os.environ.get("RTLBENCH_PORTFOLIO") == "1":
        stages.append(([], timeout))
    for flags, limit in stages:
        try:
            rc, out = tools.run([str(tools.BIN / "rIC3"), *flags, "miter.aig"], wd, limit)
        except tools.ToolTimeout:
            continue
        tail = out.strip().splitlines()[-1].strip() if out.strip() else ""
        if tail == "UNSAT":
            return "equivalent", ""
        if tail == "SAT":
            return "different", "outputs differ at some cycle after reset"
    return "unknown", f"no proof within {timeout:.0f}s"


def _counterexample(top: str, wd: Path) -> str:
    """A readable input assignment on which gold and candidate differ."""
    script = (
        f"read_verilog -sv gold.v; hierarchy -check -top {top}; {PREP}; rename {top} gold; design -stash g; "
        f"read_verilog -sv cand.v; hierarchy -check -top {top}; {PREP}; rename {top} gate; design -stash c; "
        "design -copy-from g -as gold gold; design -copy-from c -as gate gate; "
        "miter -equiv -flatten -make_outputs gold gate miter; hierarchy -top miter; "
        "tee -o cex.txt sat -prove trigger 0 -show-inputs -show-outputs -timeout 20 miter")
    try:
        tools.yosys(script, wd, 40)
    except tools.ToolTimeout:
        return ""
    p = wd / "cex.txt"
    if not p.exists():
        return ""
    rows = [l.strip() for l in p.read_text().splitlines() if re.search(r"\\(in_|gold_|gate_)", l)]
    return "\n".join(rows[:40])


def synth_timing(src: str, top: str, wd: Path | None = None, timeout: float = 240) -> Result:
    """Delay (ps) and area of a module after mapping to Sky130 hd."""
    own = wd is None
    wd = Path(tempfile.mkdtemp(prefix="rtlb-")) if own else wd
    try:
        (wd / "t.v").write_text(src)
        (wd / "abc.script").write_text(ABC_SCRIPT)
        script = (f"read_verilog -sv t.v; hierarchy -check -top {top}; {PREP}; "
                  f"synth -top {top} -noabc; dfflibmap -liberty {tools.LIB}; "
                  f"abc -liberty {tools.LIB} -script abc.script -D 1 -dont_use sky130_fd_sc_hd__lpflow*; "
                  f"tee -o stat.txt stat -liberty {tools.LIB}")
        try:
            rc, out = tools.yosys(script, wd, timeout)
        except tools.ToolTimeout:
            return Result("timeout", "synthesis timed out")
        log = (wd / "yosys.log").read_text(errors="replace") if (wd / "yosys.log").exists() else out
        if rc != 0:
            return Result("synth", log[-400:])
        delays = re.findall(r"Delay\s*=\s*([\d.]+)\s*ps", log)
        gates = re.findall(r"Gates\s*=\s*(\d+)", log)
        area = re.findall(r"Chip area for (?:top )?module.*?:\s*([\d.]+)", log)
        if not delays:
            # A module with no logic (pure wiring) maps to nothing.
            if re.search(r"Don't call ABC as there is nothing to map|no logic", log, re.I) or not gates:
                return Result("ok", "no logic to map", True, 0.0, float(area[-1]) if area else 0.0, 0)
            return Result("synth", "no delay reported")
        return Result("ok", "", True, float(delays[-1]), float(area[-1]) if area else None,
                      int(gates[-1]) if gates else None)
    finally:
        if own:
            shutil.rmtree(wd, ignore_errors=True)


def timing_report(src: str, top: str) -> str:
    """One paragraph a designer would read off the flow: the critical path's delay, depth and end points."""
    wd = Path(tempfile.mkdtemp(prefix="rtlb-"))
    try:
        res = synth_timing(src, top, wd)
        if res.status != "ok" or not res.delay_ps:
            return ""
        log = (wd / "yosys.log").read_text(errors="replace")
        ends = re.findall(r"Start-point = \S+ \((.*?)\)\.\s+End-point = \S+ \((.*?)\)\.", log)
        levels = len(re.findall(r"ABC: Path\s+\d+ --", log)) - 1
        clocked = "posedge" in strip_comments(src)
        ports = set(re.findall(r"\b(?:input|output)\b[^;,)]*?(\w+)\s*(?=[,;)])", strip_comments(src)))

        def name(raw: str, start: bool) -> str:
            sig = raw.strip().lstrip("\\").replace(" ", "")
            base = sig.split("[")[0]
            if base in ports:
                return f"{'input' if start else 'output'} `{sig}`"
            if not clocked:
                return f"internal signal `{sig}`" if not base.startswith("$") and base else "internal logic"
            if base.startswith("$") or not base:
                return "a register output" if start else "a register input"
            return f"register `{sig}`" if start else f"the input of register `{sig}`"

        where = f", from {name(ends[-1][0], True)} to {name(ends[-1][1], False)}" if ends else ""
        return (f"Timing report for the module as given (same flow): critical path {res.delay_ps:.0f} ps "
                f"through {max(levels, 1)} cell levels{where}.")
    finally:
        shutil.rmtree(wd, ignore_errors=True)


_GOLD_CACHE: dict[str, Result] = {}


def gold_timing(src: str, top: str) -> Result:
    key = hashlib.sha256((top + "\0" + src).encode()).hexdigest()
    if key not in _GOLD_CACHE:
        _GOLD_CACHE[key] = synth_timing(src, top)
    return _GOLD_CACHE[key]


def check(gold: str, cand: str, top: str, prove_timeout: float = 90,
          want_counterexample: bool = True, keep: bool = False, sequential: bool = False,
          latency: int = 0, clk: str = "clk", rst: str = "rst") -> Result:
    """Full check of a candidate rewrite against the gold module.

    With sequential=True the modules are clocked: the candidate must match the gold cycle for
    cycle after reset, or exactly `latency` cycles later when the task allows added latency.
    """
    reason = screen(cand, sequential)
    if reason:
        return Result("screen", reason)
    wd = Path(tempfile.mkdtemp(prefix="rtlb-"))
    try:
        (wd / "gold.v").write_text(gold)
        (wd / "cand.v").write_text(cand)
        try:
            err = _iverilog_lint(cand, top, wd)
            if err:
                return Result("lint", err)
            ginfo, gerr = _elaborate(gold, top, wd, "g")
            if ginfo is None:
                raise RuntimeError(f"gold module does not elaborate: {gerr}")
            cinfo, cerr = _elaborate(cand, top, wd, "c")
            if cinfo is None:
                return Result("elaborate", cerr)
            if cinfo["ports"] != ginfo["ports"]:
                missing = sorted(set(ginfo["ports"]) ^ set(cinfo["ports"]))
                changed = sorted(n for n in ginfo["ports"] if n in cinfo["ports"]
                                 and ginfo["ports"][n] != cinfo["ports"][n])
                return Result("interface", f"ports differ: missing/extra {missing}, changed {changed}")
            bad = [c for c in cinfo["cells"] if not c.startswith("$")
                   or (STATE_CELLS.match(c) and not (sequential and FLOP_CELLS.match(c)))]
            if bad:
                return Result("forbidden", f"state, latch or black-box cells: {bad[:5]}")
            if sequential:
                problem = _flop_problem(cinfo, clk)
                if problem:
                    return Result("forbidden", problem)
                verdict, detail = _prove_seq(top, wd, ginfo["ports"], clk, rst, latency, prove_timeout)
            else:
                verdict, detail = _prove(top, wd, prove_timeout)
            if verdict == "different":
                cex = _counterexample(top, wd) if (want_counterexample and not sequential) else ""
                return Result("not_equivalent", detail or "outputs differ for some input", counterexample=cex)
            if verdict != "equivalent":
                return Result("unproven", detail)
        except tools.ToolTimeout as e:
            return Result("timeout", f"{e} timed out")
        res = synth_timing(cand, top, wd)
        res.equivalent = res.status == "ok"
        return res
    finally:
        if not keep:
            shutil.rmtree(wd, ignore_errors=True)


def score(naive_delay: float, ref_delay: float, res: Result, naive_area: float | None = None,
          ref_area: float | None = None) -> dict:
    """Reward in [0, 1.2]: share of the known-achievable delay gain that was recovered.

    0 unless the candidate is proven equivalent. 1.0 means it matched the
    reference rewrite; above 1 means it beat it. Area beyond 1.5x the larger of
    the naive and reference areas is penalized.
    """
    out = {"reward": 0.0, "recovered": 0.0, "speedup": 0.0, "improved": False}
    if res.status != "ok" or res.delay_ps is None:
        return out
    gap = naive_delay - ref_delay
    rec = (naive_delay - res.delay_ps) / gap if gap > 0 else 0.0
    out["recovered"] = rec
    out["speedup"] = naive_delay / res.delay_ps if res.delay_ps > 0 else 0.0
    out["improved"] = res.delay_ps < 0.98 * naive_delay
    reward = max(0.0, min(rec, 1.2))
    if naive_area and res.area:
        budget = 1.5 * max(naive_area, ref_area or 0.0)
        if res.area > budget:
            reward = max(0.0, reward - 0.2 * (res.area / budget - 1.0))
    out["reward"] = reward
    return out
