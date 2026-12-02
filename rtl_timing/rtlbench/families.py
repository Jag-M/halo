"""Task families: each yields a slow-but-correct module and a fast reference.

Every generator takes a `random.Random` and returns an Item with
  naive  the module shown to the model (written the obvious, serial way)
  ref    a restructured module with the same function (never shown at eval time)
The generator pipeline (generate.py) proves naive == ref and measures both, and
keeps the item only if the reference is meaningfully faster after synthesis.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Item:
    family: str
    top: str
    naive: str
    ref: str
    params: dict = field(default_factory=dict)
    sequential: bool = False      # clocked design: equivalence is checked from reset
    latency: int = 0              # cycles of latency the rewrite must add (0 = cycle-exact)


# ----------------------------------------------------------------- naming ---

MODULE_WORDS = ["core", "unit", "blk", "stage", "dp", "ctl", "path", "logic", "cell", "node"]
DATA_NAMES = ["data", "din", "val", "word", "op", "arg", "src", "samp", "pix", "coef", "tap", "entry"]
VEC_NAMES = ["req", "mask", "flags", "bits", "vec", "pend", "ready", "hits", "lines", "irq"]
OUT_NAMES = ["out", "res", "result", "dout", "y", "q_next", "sel_out", "value"]
IDX_NAMES = ["idx", "pos", "index", "grant", "which", "sel", "slot"]
VALID_NAMES = ["valid", "any", "found", "hit", "nonzero", "vld"]
KEY_NAMES = ["key", "tag", "addr", "id", "code", "level"]
AMT_NAMES = ["amt", "sh", "shamt", "steps", "count", "n"]


def _top(rng: random.Random, stem: str) -> str:
    return f"{stem}_{rng.choice(MODULE_WORDS)}{rng.randrange(100)}"


def _pick(rng: random.Random, pool: list[str], used: set[str]) -> str:
    for _ in range(50):
        n = rng.choice(pool)
        if n not in used:
            used.add(n)
            return n
    n = f"{rng.choice(pool)}{len(used)}"
    used.add(n)
    return n


def clog2(n: int) -> int:
    return max(1, (n - 1).bit_length())


def _zext(expr: str, frm: int, to: int) -> str:
    return expr if to <= frm else f"{{{to - frm}'d0, {expr}}}"


# ------------------------------------------------------------ tree builder ---

def prio_tree(leaves: list[str], pfx: str, data: list[str] | None = None,
              dw: int = 0) -> tuple[list[str], str, str | None, int, str | None]:
    """Balanced priority tree over `leaves` (leaf 0 has highest priority).

    Returns (lines, valid_wire, index_wire, index_width, data_wire). The index
    is the position of the first true leaf. With `data`, also selects that
    leaf's data word. Depth is log2(n) instead of n.
    """
    n = len(leaves)
    k = max(1, (n - 1).bit_length())
    size = 1 << k
    lines: list[str] = []
    v = [leaves[i] if i < n else "1'b0" for i in range(size)]
    idx: list[str | None] = [None] * size
    d = [data[i] if data and i < n else (f"{dw}'d0" if data else None) for i in range(size)]
    for lvl in range(1, k + 1):
        nv, nidx, nd = [], [], []
        for j in range(0, len(v), 2):
            name = f"{pfx}_l{lvl}_{j // 2}"
            lines.append(f"  wire {name}_v = {v[j]} | {v[j + 1]};")
            if lvl == 1:
                lines.append(f"  wire {name}_i = ~{v[j]};")
            else:
                lines.append(f"  wire [{lvl - 1}:0] {name}_i = {v[j]} ? {{1'b0, {idx[j]}}} : {{1'b1, {idx[j + 1]}}};")
            if data:
                lines.append(f"  wire [{dw - 1}:0] {name}_d = {v[j]} ? {d[j]} : {d[j + 1]};")
                nd.append(f"{name}_d")
            nv.append(f"{name}_v")
            nidx.append(f"{name}_i")
        v, idx, d = nv, nidx, nd or [None] * len(nv)
    return lines, v[0], idx[0], k, (d[0] if data else None)


# ---------------------------------------------------------------- families ---

def fam_priority_encoder(rng: random.Random) -> Item:
    """Find the first set bit from one end; several output conventions."""
    w = rng.choice([12, 16, 20, 24, 32, 40, 48, 64])
    kind = rng.choice(["clz", "ctz", "ffs_lsb", "fls_msb"])
    style = rng.choice(["found_flag", "last_wins"])
    used: set[str] = set()
    top = _top(rng, kind)
    x = _pick(rng, VEC_NAMES, used)
    # leaf order = priority order; position p is the answer for index kinds
    if kind in ("clz",):
        leaves = [f"{x}[{w - 1 - i}]" for i in range(w)]       # p = leading zeros
    elif kind in ("ctz", "ffs_lsb"):
        leaves = [f"{x}[{i}]" for i in range(w)]               # p = bit index from LSB
    else:                                                      # fls_msb: p -> index w-1-p
        leaves = [f"{x}[{w - 1 - i}]" for i in range(w)]
    count_kind = kind in ("clz", "ctz")
    ow = clog2(w + 1) if count_kind else clog2(w)
    o = _pick(rng, IDX_NAMES if not count_kind else AMT_NAMES, used)
    vld = _pick(rng, VALID_NAMES, used)
    has_valid = (not count_kind) or rng.random() < 0.3
    ports = f"input  wire [{w - 1}:0] {x},\n  output reg  [{ow - 1}:0] {o}" + (f",\n  output reg  {vld}" if has_valid else "")
    zero_val = w if count_kind else 0

    def answer(i_expr: str) -> str:   # value for priority position i
        return f"{w - 1} - {i_expr}" if kind == "fls_msb" else i_expr

    def bit(i_expr: str) -> str:
        return f"{x}[{w - 1} - {i_expr}]" if kind in ("clz", "fls_msb") else f"{x}[{i_expr}]"

    body = [f"module {top} (\n  {ports}\n);", "  integer i;"]
    if style == "found_flag":
        body += ["  reg seen;", "  always @* begin", f"    {o} = {ow}'d{zero_val};", "    seen = 1'b0;"]
        if has_valid:
            body.append(f"    {vld} = 1'b0;")
        body += [f"    for (i = 0; i < {w}; i = i + 1) begin",
                 f"      if (!seen && {bit('i')}) begin",
                 f"        {o} = {answer('i')};", "        seen = 1'b1;"]
        if has_valid:
            body.append(f"        {vld} = 1'b1;")
        body += ["      end", "    end", "  end", "endmodule"]
    else:
        body += ["  always @* begin", f"    {o} = {ow}'d{zero_val};"]
        if has_valid:
            body.append(f"    {vld} = 1'b0;")
        body += [f"    for (i = {w - 1}; i >= 0; i = i - 1) begin",
                 f"      if ({bit('i')}) begin", f"        {o} = {answer('i')};"]
        if has_valid:
            body.append(f"        {vld} = 1'b1;")
        body += ["      end", "    end", "  end", "endmodule"]
    naive = "\n".join(body) + "\n"

    lines, v, idx, k, _ = prio_tree(leaves, "t")
    rports = ports.replace("output reg ", "output wire")
    if kind == "fls_msb":
        val = f"{w - 1} - {{{ow - k}'d0, {idx}}}" if ow > k else f"{w - 1} - {idx}"
        # W-1-p: for any W this is a constant minus a small number; keep it but on the short index
        expr = f"{v} ? ({val}) : {ow}'d0"
    else:
        ext = f"{{{ow - k}'d0, {idx}}}" if ow > k else (f"{idx}[{ow - 1}:0]" if ow < k else idx)
        expr = f"{v} ? {ext} : {ow}'d{zero_val}"
    ref = [f"module {top} (\n  {rports}\n);"] + lines + [f"  assign {o} = {expr};"]
    if has_valid:
        ref.append(f"  assign {vld} = {v};")
    ref.append("endmodule")
    return Item("priority_encoder", top, naive, "\n".join(ref) + "\n",
                {"width": w, "kind": kind, "style": style, "valid": has_valid})


def fam_priority_mux(rng: random.Random) -> Item:
    """if / else-if chain choosing one of N data words."""
    n = rng.choice([6, 8, 10, 12, 16, 20, 24])
    dw = rng.choice([4, 8, 12, 16])
    cond_kind = rng.choice(["req", "key_eq", "key_lt"])
    style = rng.choice(["ifelse", "ternary"])
    used: set[str] = set()
    top = _top(rng, "pmux")
    d = _pick(rng, DATA_NAMES, used)
    o = _pick(rng, OUT_NAMES, used)
    dflt = "dflt"
    kw = rng.choice([6, 8, 10])
    if cond_kind == "req":
        c = _pick(rng, VEC_NAMES, used)
        conds = [f"{c}[{i}]" for i in range(n)]
        cport = f"input  wire [{n - 1}:0] {c}"
    else:
        c = _pick(rng, KEY_NAMES, used)
        cport = f"input  wire [{kw - 1}:0] {c}"
        consts = rng.sample(range(1, 1 << kw), n)
        if cond_kind == "key_lt":
            consts.sort()
        conds = [f"({c} == {kw}'d{v})" if cond_kind == "key_eq" else f"({c} < {kw}'d{v})" for v in consts]
    dports = ",\n  ".join(f"input  wire [{dw - 1}:0] {d}{i}" for i in range(n))
    head = f"module {top} (\n  {cport},\n  {dports},\n  input  wire [{dw - 1}:0] {dflt},\n  output TYPE [{dw - 1}:0] {o}\n);"
    if style == "ifelse":
        body = [head.replace("TYPE", "reg "), "  always @* begin"]
        for i in range(n):
            body.append(f"    {'if' if i == 0 else 'else if'} ({conds[i]}) {o} = {d}{i};")
        body += [f"    else {o} = {dflt};", "  end", "endmodule"]
    else:
        body = [head.replace("TYPE", "wire"), f"  assign {o} ="]
        for i in range(n):
            body.append(f"    {conds[i]} ? {d}{i} :")
        body += [f"    {dflt};", "endmodule"]
    naive = "\n".join(body) + "\n"
    cw = [f"c{i}" for i in range(n)]
    lines = [f"  wire c{i} = {conds[i]};" for i in range(n)]
    tl, v, _, _, dsel = prio_tree(cw, "t", [f"{d}{i}" for i in range(n)], dw)
    ref = [head.replace("TYPE", "wire")] + lines + tl + [f"  assign {o} = {v} ? {dsel} : {dflt};", "endmodule"]
    return Item("priority_mux", top, naive, "\n".join(ref) + "\n",
                {"n": n, "width": dw, "cond": cond_kind, "style": style})


def fam_minmax(rng: random.Random) -> Item:
    """Maximum or minimum of N values, optionally with its index."""
    n = rng.randint(4, 16)
    w = rng.randint(4, 16)
    op = rng.choice(["max", "min"])
    want = rng.choice(["value", "index", "both"])
    used: set[str] = set()
    top = _top(rng, op)
    d = _pick(rng, DATA_NAMES, used)
    o = _pick(rng, OUT_NAMES, used)
    ix = _pick(rng, IDX_NAMES, used)
    iw = clog2(n)
    cmp = ">" if op == "max" else "<"
    outs = []
    if want in ("value", "both"):
        outs.append(f"output wire [{w - 1}:0] {o}")
    if want in ("index", "both"):
        outs.append(f"output wire [{iw - 1}:0] {ix}")
    head = (f"module {top} (\n  " + ",\n  ".join(f"input  wire [{w - 1}:0] {d}{i}" for i in range(n))
            + ",\n  " + ",\n  ".join(outs) + "\n);")
    body = [head, f"  reg [{w - 1}:0] best;", f"  reg [{iw - 1}:0] best_i;", "  always @* begin",
            f"    best = {d}0;", f"    best_i = {iw}'d0;"]
    for i in range(1, n):
        body.append(f"    if ({d}{i} {cmp} best) begin best = {d}{i}; best_i = {iw}'d{i}; end")
    body.append("  end")
    if want in ("value", "both"):
        body.append(f"  assign {o} = best;")
    if want in ("index", "both"):
        body.append(f"  assign {ix} = best_i;")
    body.append("endmodule")
    naive = "\n".join(body) + "\n"
    # tournament: left wins ties, so the earliest best element is kept
    lines = []
    cur = [(f"{d}{i}", f"{iw}'d{i}") for i in range(n)]
    lvl = 0
    while len(cur) > 1:
        nxt = []
        for j in range(0, len(cur) - 1, 2):
            (lv, li), (rv, ri) = cur[j], cur[j + 1]
            nm = f"m{lvl}_{j // 2}"
            lines.append(f"  wire {nm}_s = {rv} {cmp} {lv};")
            lines.append(f"  wire [{w - 1}:0] {nm}_v = {nm}_s ? {rv} : {lv};")
            lines.append(f"  wire [{iw - 1}:0] {nm}_i = {nm}_s ? {ri} : {li};")
            nxt.append((f"{nm}_v", f"{nm}_i"))
        if len(cur) % 2:
            nxt.append(cur[-1])
        cur, lvl = nxt, lvl + 1
    ref = [head] + lines
    if want in ("value", "both"):
        ref.append(f"  assign {o} = {cur[0][0]};")
    if want in ("index", "both"):
        ref.append(f"  assign {ix} = {cur[0][1]};")
    ref.append("endmodule")
    return Item("minmax", top, naive, "\n".join(ref) + "\n", {"n": n, "width": w, "op": op, "want": want})


def fam_late_select(rng: random.Random) -> Item:
    """A late-arriving condition picks an operand that then feeds arithmetic."""
    w = rng.choice([12, 16, 20, 24, 32])
    cond_kind = rng.choice(["sum_gt", "lt", "eq_sum", "parity_sum"])
    op = rng.choice(["add", "sub", "add_const", "lt"])
    used: set[str] = set()
    top = _top(rng, "selop")
    a, b, c_, p, q, r = (_pick(rng, DATA_NAMES + KEY_NAMES, used) for _ in range(6))
    o = _pick(rng, OUT_NAMES, used)
    cond = {"sum_gt": f"(({p} + {q}) > {r})", "lt": f"(({p} - {q}) < {r})",
            "eq_sum": f"(({p} + {q}) == {r})", "parity_sum": f"(^({p} + {q} + {r}))"}[cond_kind]
    ow = 1 if op == "lt" else w
    k1, k2 = rng.randrange(1, 1 << (w - 1)), rng.randrange(1, 1 << (w - 1))
    ins = [p, q, r, a] + ([b, c_] if op != "add_const" else [])
    head = (f"module {top} (\n  " + ",\n  ".join(f"input  wire [{w - 1}:0] {s}" for s in ins)
            + f",\n  output wire {'[' + str(w - 1) + ':0] ' if ow > 1 else ''}{o}\n);")
    if op == "add":
        n_expr, r_expr = f"pick + {c_}", f"take ? ({a} + {c_}) : ({b} + {c_})"
        pick = f"take ? {a} : {b}"
    elif op == "sub":
        n_expr, r_expr = f"pick - {c_}", f"take ? ({a} - {c_}) : ({b} - {c_})"
        pick = f"take ? {a} : {b}"
    elif op == "lt":
        n_expr, r_expr = f"pick < {c_}", f"take ? ({a} < {c_}) : ({b} < {c_})"
        pick = f"take ? {a} : {b}"
    else:
        n_expr, r_expr = f"{a} + pick", f"take ? ({a} + {w}'d{k1}) : ({a} + {w}'d{k2})"
        pick = f"take ? {w}'d{k1} : {w}'d{k2}"
    naive = "\n".join([head, f"  wire take = {cond};", f"  wire [{w - 1}:0] pick = {pick};",
                       f"  assign {o} = {n_expr};", "endmodule"]) + "\n"
    ref = "\n".join([head, f"  wire take = {cond};", f"  assign {o} = {r_expr};", "endmodule"]) + "\n"
    return Item("late_select", top, naive, ref, {"width": w, "cond": cond_kind, "op": op})


def fam_serial_shift(rng: random.Random) -> Item:
    """Variable shift or rotate written as a loop of single-bit steps."""
    w = rng.randint(6, 40)
    kind = rng.choice(["shl", "shr", "rol", "ror", "sra"])
    used: set[str] = set()
    top = _top(rng, kind)
    x = _pick(rng, DATA_NAMES, used)
    s = _pick(rng, AMT_NAMES, used)
    o = _pick(rng, OUT_NAMES, used)
    sw = clog2(w)
    steps = (1 << sw) - 1
    head = (f"module {top} (\n  input  wire [{w - 1}:0] {x},\n  input  wire [{sw - 1}:0] {s},\n"
            f"  output TYPE [{w - 1}:0] {o}\n);")
    step = {"shl": f"{{{o}[{w - 2}:0], 1'b0}}", "shr": f"{{1'b0, {o}[{w - 1}:1]}}",
            "rol": f"{{{o}[{w - 2}:0], {o}[{w - 1}]}}", "ror": f"{{{o}[0], {o}[{w - 1}:1]}}",
            "sra": f"{{{o}[{w - 1}], {o}[{w - 1}:1]}}"}[kind]
    naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", "  always @* begin", f"    {o} = {x};",
                       f"    for (i = 0; i < {steps}; i = i + 1)", f"      if (i < {s}) {o} = {step};",
                       "  end", "endmodule"]) + "\n"
    pow2 = (1 << sw) == w
    if kind == "shl":
        expr = f"{x} << {s}"
    elif kind == "shr":
        expr = f"{x} >> {s}"
    elif kind == "sra":
        expr = f"$signed({x}) >>> {s}"
    else:
        # log-depth rotate: one mux stage per bit of the amount (works for any width)
        lines, cur = [], x
        for b in range(sw):
            amt = (1 << b) % w
            nm = f"r{b}"
            if amt == 0:
                rot = cur
            elif kind == "rol":
                rot = f"{{{cur}[{w - 1 - amt}:0], {cur}[{w - 1}:{w - amt}]}}"
            else:
                rot = f"{{{cur}[{amt - 1}:0], {cur}[{w - 1}:{amt}]}}"
            lines.append(f"  wire [{w - 1}:0] {nm} = {s}[{b}] ? {rot} : {cur};")
            cur = nm
        ref = "\n".join([head.replace("TYPE", "wire")] + lines + [f"  assign {o} = {cur};", "endmodule"]) + "\n"
        return Item("serial_shift", top, naive, ref, {"width": w, "kind": kind, "pow2": pow2})
    ref = "\n".join([head.replace("TYPE", "wire"), f"  assign {o} = {expr};", "endmodule"]) + "\n"
    return Item("serial_shift", top, naive, ref, {"width": w, "kind": kind, "pow2": pow2})


def fam_normalize(rng: random.Random) -> Item:
    """Shift left until the top bit is set, counting the steps."""
    w = rng.randint(6, 40)
    used: set[str] = set()
    top = _top(rng, "norm")
    x = _pick(rng, DATA_NAMES, used)
    o = _pick(rng, OUT_NAMES, used)
    e = _pick(rng, AMT_NAMES, used)
    ew = clog2(w)
    head = (f"module {top} (\n  input  wire [{w - 1}:0] {x},\n  output TYPE [{w - 1}:0] {o},\n"
            f"  output TYPE [{ew - 1}:0] {e}\n);")
    naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", "  always @* begin", f"    {o} = {x};",
                       f"    {e} = {ew}'d0;", f"    for (i = 0; i < {w - 1}; i = i + 1)",
                       f"      if (!{o}[{w - 1}]) begin", f"        {o} = {o} << 1;", f"        {e} = {e} + {ew}'d1;",
                       "      end", "  end", "endmodule"]) + "\n"
    leaves = [f"{x}[{w - 1 - i}]" for i in range(w)]
    lines, v, idx, k, _ = prio_tree(leaves, "t")
    ext = f"{idx}[{ew - 1}:0]" if k > ew else idx
    ref = "\n".join([head.replace("TYPE", "wire")] + lines +
                    [f"  assign {e} = {v} ? {ext} : {ew}'d{w - 1};", f"  assign {o} = {x} << {e};", "endmodule"]) + "\n"
    return Item("normalize", top, naive, ref, {"width": w})


def fam_first_match(rng: random.Random) -> Item:
    """Index of the first table entry equal to a key."""
    n = rng.choice([6, 8, 12, 16, 24])
    kw = rng.choice([4, 6, 8, 10])
    style = rng.choice(["found_flag", "last_wins"])
    used: set[str] = set()
    top = _top(rng, "match")
    key = _pick(rng, KEY_NAMES, used)
    ent = _pick(rng, DATA_NAMES, used)
    ix = _pick(rng, IDX_NAMES, used)
    hit = _pick(rng, VALID_NAMES, used)
    iw = clog2(n)
    head = (f"module {top} (\n  input  wire [{kw - 1}:0] {key},\n  input  wire [{n * kw - 1}:0] {ent},\n"
            f"  output TYPE [{iw - 1}:0] {ix},\n  output TYPE {hit}\n);")
    slot = f"{ent}[i*{kw} +: {kw}]"
    if style == "found_flag":
        loop = [f"    for (i = 0; i < {n}; i = i + 1)", f"      if (!{hit} && {slot} == {key}) begin",
                f"        {ix} = i;", f"        {hit} = 1'b1;", "      end"]
    else:
        loop = [f"    for (i = {n - 1}; i >= 0; i = i - 1)", f"      if ({slot} == {key}) begin",
                f"        {ix} = i;", f"        {hit} = 1'b1;", "      end"]
    naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", "  always @* begin", f"    {ix} = {iw}'d0;",
                       f"    {hit} = 1'b0;"] + loop + ["  end", "endmodule"]) + "\n"
    lines = [f"  wire e{i} = ({ent}[{i * kw + kw - 1}:{i * kw}] == {key});" for i in range(n)]
    tl, v, idx, k, _ = prio_tree([f"e{i}" for i in range(n)], "t")
    ext = f"{idx}[{iw - 1}:0]" if k > iw else idx
    ref = "\n".join([head.replace("TYPE", "wire")] + lines + tl +
                    [f"  assign {ix} = {v} ? {ext} : {iw}'d0;", f"  assign {hit} = {v};", "endmodule"]) + "\n"
    return Item("first_match", top, naive, ref, {"n": n, "key_width": kw, "style": style})


def fam_ripple_arith(rng: random.Random) -> Item:
    """Bit-serial arithmetic written out by hand: adder, subtractor, comparator, incrementer."""
    w = rng.randint(8, 56)
    kind = rng.choice(["add", "sub", "lt", "eq_sum"])
    used: set[str] = set()
    top = _top(rng, "bit" + kind)
    a, b = _pick(rng, DATA_NAMES, used), _pick(rng, DATA_NAMES, used)
    o = _pick(rng, OUT_NAMES, used)
    if kind in ("add", "sub"):
        head = (f"module {top} (\n  input  wire [{w - 1}:0] {a},\n  input  wire [{w - 1}:0] {b},\n"
                f"  output TYPE [{w}:0] {o}\n);")
        bb = b if kind == "add" else f"~{b}"
        naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", "  reg carry;", "  always @* begin",
                           f"    carry = 1'b{0 if kind == 'add' else 1};", f"    for (i = 0; i < {w}; i = i + 1) begin",
                           f"      {o}[i] = {a}[i] ^ ({bb.replace(b, b + '[i]')}) ^ carry;",
                           f"      carry = ({a}[i] & ({bb.replace(b, b + '[i]')})) | (carry & ({a}[i] ^ ({bb.replace(b, b + '[i]')})));",
                           "    end", f"    {o}[{w}] = carry;", "  end", "endmodule"]) + "\n"
        expr = f"{{1'b0, {a}}} + {{1'b0, {b}}}" if kind == "add" else f"{{1'b0, {a}}} + {{1'b0, ~{b}}} + {w + 1}'d1"
        ref = "\n".join([head.replace("TYPE", "wire"), f"  assign {o} = {expr};", "endmodule"]) + "\n"
    elif kind == "lt":
        head = (f"module {top} (\n  input  wire [{w - 1}:0] {a},\n  input  wire [{w - 1}:0] {b},\n"
                f"  output TYPE {o}\n);")
        naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", "  always @* begin", f"    {o} = 1'b0;",
                           f"    for (i = 0; i < {w}; i = i + 1)",
                           f"      {o} = (~{a}[i] & {b}[i]) | (~({a}[i] ^ {b}[i]) & {o});", "  end", "endmodule"]) + "\n"
        ref = "\n".join([head.replace("TYPE", "wire"), f"  assign {o} = {a} < {b};", "endmodule"]) + "\n"
    elif kind == "inc":
        head = (f"module {top} (\n  input  wire [{w - 1}:0] {a},\n  input  wire {b},\n"
                f"  output TYPE [{w - 1}:0] {o}\n);")
        naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", "  reg carry;", "  always @* begin",
                           f"    carry = {b};", f"    for (i = 0; i < {w}; i = i + 1) begin",
                           f"      {o}[i] = {a}[i] ^ carry;", f"      carry = {a}[i] & carry;", "    end", "  end",
                           "endmodule"]) + "\n"
        ref = "\n".join([head.replace("TYPE", "wire"), f"  assign {o} = {a} + {{{w - 1}'d0, {b}}};", "endmodule"]) + "\n"
    else:
        c = _pick(rng, DATA_NAMES, used)
        head = (f"module {top} (\n  input  wire [{w - 1}:0] {a},\n  input  wire [{w - 1}:0] {b},\n"
                f"  input  wire [{w - 1}:0] {c},\n  output TYPE {o}\n);")
        naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", "  reg carry;", f"  reg [{w - 1}:0] s;",
                           "  always @* begin", "    carry = 1'b0;", f"    for (i = 0; i < {w}; i = i + 1) begin",
                           f"      s[i] = {a}[i] ^ {b}[i] ^ carry;",
                           f"      carry = ({a}[i] & {b}[i]) | (carry & ({a}[i] ^ {b}[i]));", "    end",
                           f"    {o} = (s == {c});", "  end", "endmodule"]) + "\n"
        ref = "\n".join([head.replace("TYPE", "wire"), f"  assign {o} = (({a} + {b}) == {c});", "endmodule"]) + "\n"
    return Item("ripple_arith", top, naive, ref, {"width": w, "kind": kind})


def fam_popcount(rng: random.Random) -> Item:
    """Count set bits (optionally compare to a threshold) with a running counter."""
    w = rng.randint(8, 36)
    kind = rng.choice(["count", "ge_thresh", "parity_of_count"])
    used: set[str] = set()
    top = _top(rng, "ones")
    x = _pick(rng, VEC_NAMES, used)
    o = _pick(rng, OUT_NAMES, used)
    cw = clog2(w + 1)
    th = rng.randrange(2, w - 1)
    ow = cw if kind == "count" else 1
    orng = f"[{ow - 1}:0] " if ow > 1 else ""
    head = f"module {top} (\n  input  wire [{w - 1}:0] {x},\n  output TYPE {orng}{o}\n);"
    fin = {"count": "cnt", "ge_thresh": f"(cnt >= {cw}'d{th})", "parity_of_count": "cnt[0]"}[kind]
    naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", f"  reg [{cw - 1}:0] cnt;", "  always @* begin",
                       f"    cnt = {cw}'d0;", f"    for (i = 0; i < {w}; i = i + 1)",
                       f"      if ({x}[i]) cnt = cnt + {cw}'d1;", f"    {o} = {fin};", "  end", "endmodule"]) + "\n"
    # balanced adder tree over zero-extended bits
    lines, cur, lvl = [], [(f"{x}[{i}]", 1) for i in range(w)], 0
    while len(cur) > 1:
        nxt = []
        for j in range(0, len(cur) - 1, 2):
            (l, lw), (r, rw) = cur[j], cur[j + 1]
            nw = min(max(lw, rw) + 1, cw)
            nm = f"s{lvl}_{j // 2}"
            lines.append(f"  wire [{nw - 1}:0] {nm} = {_zext(l, lw, nw)} + {_zext(r, rw, nw)};")
            nxt.append((nm, nw))
        if len(cur) % 2:
            nxt.append(cur[-1])
        cur, lvl = nxt, lvl + 1
    tot, tw = cur[0]
    lines.append(f"  wire [{cw - 1}:0] cnt = {_zext(tot, tw, cw)};")
    if kind == "parity_of_count":
        lines = []
        fin = f"^{x}"
    ref = "\n".join([head.replace("TYPE", "wire")] + lines + [f"  assign {o} = {fin};", "endmodule"]) + "\n"
    return Item("popcount", top, naive, ref, {"width": w, "kind": kind})


def fam_prefix_scan(rng: random.Random) -> Item:
    """Running OR / AND / XOR across a vector (thermometer masks, Gray decode)."""
    w = rng.randint(12, 64)
    op, sym = rng.choice([("or", "|"), ("and", "&"), ("xor", "^")])
    direction = rng.choice(["up", "down"])
    used: set[str] = set()
    top = _top(rng, "scan" + op)
    x = _pick(rng, VEC_NAMES, used)
    o = _pick(rng, OUT_NAMES, used)
    head = f"module {top} (\n  input  wire [{w - 1}:0] {x},\n  output TYPE [{w - 1}:0] {o}\n);"
    if direction == "up":
        loop = [f"    {o}[0] = {x}[0];", f"    for (i = 1; i < {w}; i = i + 1)", f"      {o}[i] = {o}[i-1] {sym} {x}[i];"]
    else:
        loop = [f"    {o}[{w - 1}] = {x}[{w - 1}];", f"    for (i = {w - 2}; i >= 0; i = i - 1)",
                f"      {o}[i] = {o}[i+1] {sym} {x}[i];"]
    naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", "  always @* begin"] + loop + ["  end", "endmodule"]) + "\n"
    # Kogge-Stone style parallel prefix
    lines, cur, dist, lvl = [], x, 1, 0
    while dist < w:
        nm = f"p{lvl}"
        if direction == "up":
            shifted = f"{{{cur}[{w - 1 - dist}:0], {dist}'d0}}" if op != "and" else f"{{{cur}[{w - 1 - dist}:0], {{{dist}{{1'b1}}}}}}"
        else:
            shifted = f"{{{dist}'d0, {cur}[{w - 1}:{dist}]}}" if op != "and" else f"{{{{{dist}{{1'b1}}}}, {cur}[{w - 1}:{dist}]}}"
        lines.append(f"  wire [{w - 1}:0] {nm} = {cur} {sym} {shifted};")
        cur, dist, lvl = nm, dist * 2, lvl + 1
    ref = "\n".join([head.replace("TYPE", "wire")] + lines + [f"  assign {o} = {cur};", "endmodule"]) + "\n"
    return Item("prefix_scan", top, naive, ref, {"width": w, "op": op, "dir": direction})


def fam_abs_diff(rng: random.Random) -> Item:
    """|a - b| or a clamp, computed in series."""
    w = rng.randint(8, 40)
    kind = rng.choice(["absdiff", "abs", "condneg"])
    used: set[str] = set()
    top = _top(rng, kind)
    a, b = _pick(rng, DATA_NAMES, used), _pick(rng, DATA_NAMES, used)
    o = _pick(rng, OUT_NAMES, used)
    if kind == "absdiff":
        head = (f"module {top} (\n  input  wire [{w - 1}:0] {a},\n  input  wire [{w - 1}:0] {b},\n"
                f"  output wire [{w - 1}:0] {o}\n);")
        naive = "\n".join([head, f"  wire [{w}:0] diff = {{1'b0, {a}}} - {{1'b0, {b}}};",
                           f"  assign {o} = diff[{w}] ? (~diff[{w - 1}:0] + {w}'d1) : diff[{w - 1}:0];", "endmodule"]) + "\n"
        ref = "\n".join([head, f"  wire [{w - 1}:0] ab = {a} - {b};", f"  wire [{w - 1}:0] ba = {b} - {a};",
                         f"  assign {o} = ({a} < {b}) ? ba : ab;", "endmodule"]) + "\n"
    elif kind == "abs":
        head = (f"module {top} (\n  input  wire [{w - 1}:0] {a},\n  input  wire [{w - 1}:0] {b},\n"
                f"  output wire [{w - 1}:0] {o}\n);")
        naive = "\n".join([head, f"  wire [{w - 1}:0] sum = {a} + {b};",
                           f"  assign {o} = sum[{w - 1}] ? (~sum + {w}'d1) : sum;", "endmodule"]) + "\n"
        ref = "\n".join([head, f"  wire [{w - 1}:0] sum = {a} + {b};",
                         f"  wire [{w - 1}:0] negsum = {w}'d0 - {a} - {b};",
                         f"  assign {o} = sum[{w - 1}] ? negsum : sum;", "endmodule"]) + "\n"
    else:
        c = _pick(rng, DATA_NAMES, used)
        head = (f"module {top} (\n  input  wire [{w - 1}:0] {a},\n  input  wire [{w - 1}:0] {b},\n"
                f"  input  wire [{w - 1}:0] {c},\n  output wire [{w - 1}:0] {o}\n);")
        naive = "\n".join([head, f"  wire neg = ({a} < {b});", f"  wire [{w - 1}:0] m = neg ? (~{c} + {w}'d1) : {c};",
                           f"  assign {o} = m + {a};", "endmodule"]) + "\n"
        ref = "\n".join([head, f"  wire neg = ({a} < {b});",
                         f"  assign {o} = neg ? ({a} - {c}) : ({a} + {c});", "endmodule"]) + "\n"
    return Item("abs_diff", top, naive, ref, {"width": w, "kind": kind})


def fam_onehot_decode(rng: random.Random) -> Item:
    """One-hot to binary, or select a word by one-hot, written as a last-wins loop."""
    n = rng.choice([8, 12, 16, 24, 32])
    kind = rng.choice(["encode", "select"])
    dw = rng.choice([4, 8, 12])
    used: set[str] = set()
    top = _top(rng, "oh" + kind)
    oh = _pick(rng, VEC_NAMES, used)
    o = _pick(rng, OUT_NAMES, used)
    d = _pick(rng, DATA_NAMES, used)
    iw = clog2(n)
    if kind == "encode":
        head = f"module {top} (\n  input  wire [{n - 1}:0] {oh},\n  output TYPE [{iw - 1}:0] {o}\n);"
        naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", "  always @* begin", f"    {o} = {iw}'d0;",
                           f"    for (i = 0; i < {n}; i = i + 1)", f"      if ({oh}[i]) {o} = {o} | i[{iw - 1}:0];",
                           "  end", "endmodule"]) + "\n"
        terms = []
        for b in range(iw):
            bits = [f"{oh}[{i}]" for i in range(n) if (i >> b) & 1]
            terms.append(f"  assign {o}[{b}] = " + (" | ".join(bits) if bits else "1'b0") + ";")
        ref = "\n".join([head.replace("TYPE", "wire")] + terms + ["endmodule"]) + "\n"
    else:
        head = (f"module {top} (\n  input  wire [{n - 1}:0] {oh},\n  input  wire [{n * dw - 1}:0] {d},\n"
                f"  output TYPE [{dw - 1}:0] {o}\n);")
        naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", "  always @* begin", f"    {o} = {dw}'d0;",
                           f"    for (i = 0; i < {n}; i = i + 1)", f"      if ({oh}[i]) {o} = {o} | {d}[i*{dw} +: {dw}];",
                           "  end", "endmodule"]) + "\n"
        ands = [f"({{{dw}{{{oh}[{i}]}}}} & {d}[{i * dw + dw - 1}:{i * dw}])" for i in range(n)]
        lines, cur, lvl = [], ands, 0
        while len(cur) > 1:
            nxt = []
            for j in range(0, len(cur) - 1, 2):
                nm = f"o{lvl}_{j // 2}"
                lines.append(f"  wire [{dw - 1}:0] {nm} = {cur[j]} | {cur[j + 1]};")
                nxt.append(nm)
            if len(cur) % 2:
                nxt.append(cur[-1])
            cur, lvl = nxt, lvl + 1
        ref = "\n".join([head.replace("TYPE", "wire")] + lines + [f"  assign {o} = {cur[0]};", "endmodule"]) + "\n"
    return Item("onehot_decode", top, naive, ref, {"n": n, "kind": kind, "width": dw})


def fam_adder_chain(rng: random.Random) -> Item:
    """Sum of N operands written as a left-to-right chain (control: synthesis already fixes this)."""
    n = rng.choice([5, 6, 8, 10])
    w = rng.choice([8, 12, 16])
    used: set[str] = set()
    top = _top(rng, "sum")
    d = _pick(rng, DATA_NAMES, used)
    o = _pick(rng, OUT_NAMES, used)
    head = (f"module {top} (\n  " + ",\n  ".join(f"input  wire [{w - 1}:0] {d}{i}" for i in range(n))
            + f",\n  output TYPE [{w - 1}:0] {o}\n);")
    body = [head.replace("TYPE", "reg "), "  always @* begin", f"    {o} = {d}0;"]
    body += [f"    {o} = {o} + {d}{i};" for i in range(1, n)] + ["  end", "endmodule"]
    cur, lines, lvl = [f"{d}{i}" for i in range(n)], [], 0
    while len(cur) > 1:
        nxt = []
        for j in range(0, len(cur) - 1, 2):
            nm = f"s{lvl}_{j // 2}"
            lines.append(f"  wire [{w - 1}:0] {nm} = {cur[j]} + {cur[j + 1]};")
            nxt.append(nm)
        if len(cur) % 2:
            nxt.append(cur[-1])
        cur, lvl = nxt, lvl + 1
    ref = "\n".join([head.replace("TYPE", "wire")] + lines + [f"  assign {o} = {cur[0]};", "endmodule"]) + "\n"
    return Item("adder_chain", top, "\n".join(body) + "\n", ref, {"n": n, "width": w})


def fam_xor_network(rng: random.Random) -> Item:
    """CRC / LFSR update over a data word, written as a bit-serial loop."""
    cw = rng.randint(5, 20)
    dw = rng.randint(6, 24)
    poly = rng.randrange(1, 1 << cw) | 1
    used: set[str] = set()
    top = _top(rng, "crc")
    st = _pick(rng, ["crc_in", "state", "lfsr", "seed", "sig"], used)
    d = _pick(rng, DATA_NAMES, used)
    o = _pick(rng, ["crc_out", "next_state", "lfsr_next", "sig_out", "check"], used)
    head = (f"module {top} (\n  input  wire [{cw - 1}:0] {st},\n  input  wire [{dw - 1}:0] {d},\n"
            f"  output TYPE [{cw - 1}:0] {o}\n);")
    naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", "  reg fb;", "  always @* begin", f"    {o} = {st};",
                       f"    for (i = {dw - 1}; i >= 0; i = i - 1) begin", f"      fb = {o}[{cw - 1}] ^ {d}[i];",
                       f"      {o} = {{{o}[{cw - 2}:0], 1'b0}} ^ (fb ? {cw}'h{poly:x} : {cw}'h0);", "    end", "  end",
                       "endmodule"]) + "\n"
    state = [frozenset([f"{st}[{j}]"]) for j in range(cw)]          # state[j] = set of inputs XORed
    for i in range(dw - 1, -1, -1):
        fb = state[cw - 1] ^ frozenset([f"{d}[{i}]"])
        nxt = [frozenset()] + state[:-1]
        state = [(nxt[j] ^ fb) if (poly >> j) & 1 else nxt[j] for j in range(cw)]
    lines = []
    for j in range(cw):
        terms = sorted(state[j])
        lines.append(f"  assign {o}[{j}] = " + (f"^{{{', '.join(terms)}}}" if terms else "1'b0") + ";")
    ref = "\n".join([head.replace("TYPE", "wire")] + lines + ["endmodule"]) + "\n"
    return Item("xor_network", top, naive, ref, {"state": cw, "data": dw, "poly": poly})


def fam_mod_const(rng: random.Random) -> Item:
    """Remainder modulo a small constant, computed one bit at a time."""
    w = rng.randint(10, 32)
    m = rng.choice([3, 5, 6, 7, 9, 10, 11, 13])
    kind = rng.choice(["rem", "divisible"])
    used: set[str] = set()
    top = _top(rng, f"mod{m}")
    x = _pick(rng, DATA_NAMES, used)
    o = _pick(rng, OUT_NAMES, used)
    rw = clog2(m)
    orng = f"[{rw - 1}:0] " if kind == "rem" else ""
    head = f"module {top} (\n  input  wire [{w - 1}:0] {x},\n  output TYPE {orng}{o}\n);"
    fin = "r" if kind == "rem" else f"(r == {rw}'d0)"
    naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", f"  reg [{rw - 1}:0] r;", f"  reg [{rw}:0] t;",
                       "  always @* begin", f"    r = {rw}'d0;", f"    for (i = {w - 1}; i >= 0; i = i - 1) begin",
                       f"      t = {{r, {x}[i]}};", f"      r = (t >= {rw + 1}'d{m}) ? t - {rw + 1}'d{m} : t;", "    end",
                       f"    {o} = {fin};", "  end", "endmodule"]) + "\n"
    funcs: dict[str, str] = {}
    lines: list[str] = []
    chunk = 3

    def leaf_fn(n: int) -> str:
        nm = f"leaf{n}"
        if nm not in funcs:
            rows = "".join(f"      {n}'d{v}: {nm} = {rw}'d{v % m};\n" for v in range(1 << n))
            funcs[nm] = (f"  function [{rw - 1}:0] {nm}(input [{n - 1}:0] v);\n    case (v)\n{rows}"
                         f"      default: {nm} = {rw}'d0;\n    endcase\n  endfunction")
        return nm

    def comb_fn(c: int) -> str:
        nm = f"join{c}"
        if nm not in funcs:
            rows = "".join(f"      {{{rw}'d{a}, {rw}'d{b}}}: {nm} = {rw}'d{(a * c + b) % m};\n"
                           for a in range(m) for b in range(m))
            funcs[nm] = (f"  function [{rw - 1}:0] {nm}(input [{rw - 1}:0] hi, input [{rw - 1}:0] lo);\n"
                         f"    case ({{hi, lo}})\n{rows}      default: {nm} = {rw}'d0;\n    endcase\n  endfunction")
        return nm

    segs = []                                       # (wire, low bit, length), from LSB up
    lo = 0
    while lo < w:
        n = min(chunk, w - lo)
        nm = f"g0_{len(segs)}"
        sel = f"{x}[{lo + n - 1}:{lo}]" if n > 1 else f"{x}[{lo}]"
        lines.append(f"  wire [{rw - 1}:0] {nm} = {leaf_fn(n)}({sel});")
        segs.append((nm, n))
        lo += n
    lvl = 1
    while len(segs) > 1:
        nxt = []
        for j in range(0, len(segs) - 1, 2):
            (ln, ll), (hn, hl) = segs[j], segs[j + 1]
            nm = f"g{lvl}_{j // 2}"
            lines.append(f"  wire [{rw - 1}:0] {nm} = {comb_fn(pow(2, ll, m))}({hn}, {ln});")
            nxt.append((nm, ll + hl))
        if len(segs) % 2:
            nxt.append(segs[-1])
        segs, lvl = nxt, lvl + 1
    fin_r = segs[0][0] if kind == "rem" else f"({segs[0][0]} == {rw}'d0)"
    ref = "\n".join([head.replace("TYPE", "wire")] + list(funcs.values()) + lines +
                    [f"  assign {o} = {fin_r};", "endmodule"]) + "\n"
    return Item("mod_const", top, naive, ref, {"width": w, "modulus": m, "kind": kind})


def fam_shift_add_mul(rng: random.Random) -> Item:
    """Multiplier written as a loop of conditional shifted adds."""
    wa, wb = rng.randint(4, 9), rng.randint(4, 8)
    used: set[str] = set()
    top = _top(rng, "mul")
    a, b = _pick(rng, DATA_NAMES, used), _pick(rng, DATA_NAMES, used)
    o = _pick(rng, ["prod", "product", "p", "res", "out"], used)
    ow = wa + wb
    head = (f"module {top} (\n  input  wire [{wa - 1}:0] {a},\n  input  wire [{wb - 1}:0] {b},\n"
            f"  output TYPE [{ow - 1}:0] {o}\n);")
    naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", "  always @* begin", f"    {o} = {ow}'d0;",
                       f"    for (i = 0; i < {wb}; i = i + 1)", f"      if ({b}[i]) {o} = {o} + ({{{wb}'d0, {a}}} << i);",
                       "  end", "endmodule"]) + "\n"
    ref = "\n".join([head.replace("TYPE", "wire"), f"  assign {o} = {a} * {b};", "endmodule"]) + "\n"
    return Item("shift_add_mul", top, naive, ref, {"wa": wa, "wb": wb})


def fam_running_sum(rng: random.Random) -> Item:
    """Cumulative sums of an array, each output feeding the next adder."""
    n = rng.choice([4, 5, 6, 8])
    w = rng.choice([8, 12, 16])
    used: set[str] = set()
    top = _top(rng, "cumsum")
    x = _pick(rng, DATA_NAMES, used)
    o = _pick(rng, ["acc", "sums", "total", "psum", "run"], used)
    head = (f"module {top} (\n  input  wire [{n * w - 1}:0] {x},\n  output TYPE [{n * w - 1}:0] {o}\n);")
    naive = "\n".join([head.replace("TYPE", "reg "), "  integer i;", f"  reg [{w - 1}:0] acc_r;", "  always @* begin",
                       f"    acc_r = {w}'d0;", f"    for (i = 0; i < {n}; i = i + 1) begin",
                       f"      acc_r = acc_r + {x}[i*{w} +: {w}];", f"      {o}[i*{w} +: {w}] = acc_r;", "    end", "  end",
                       "endmodule"]) + "\n"
    lines = []
    for i in range(n):
        terms = " + ".join(f"{x}[{j * w + w - 1}:{j * w}]" for j in range(i + 1))
        lines.append(f"  assign {o}[{i * w + w - 1}:{i * w}] = {terms};")
    ref = "\n".join([head.replace("TYPE", "wire")] + lines + ["endmodule"]) + "\n"
    return Item("running_sum", top, naive, ref, {"n": n, "width": w})




# ------------------------------------------------------- sequential families ---
# One clock `clk`, rising edge, synchronous active-high reset `rst` that clears every register.

def _clocked(top: str, ports: list[str], regs: list[str], resets: list[str], body: list[str]) -> str:
    out = [f"module {top} (\n  input  wire clk,\n  input  wire rst,\n  " + ",\n  ".join(ports) + "\n);"]
    out += [f"  {r}" for r in regs]
    out += ["  always @(posedge clk) begin", "    if (rst) begin"]
    out += [f"      {r} <= 0;" for r in resets]
    out += ["    end else begin"] + [f"      {b}" for b in body] + ["    end", "  end", "endmodule"]
    return "\n".join(out) + "\n"


def fam_fir(rng: random.Random) -> Item:
    """FIR filter in direct form: a delay line feeding one wide sum of products."""
    n = rng.randint(3, 6)
    wx = rng.randint(4, 8)
    wc = rng.randint(4, 7)
    coef = [rng.randrange(1, 1 << wc) for _ in range(n)]
    used: set[str] = set()
    top = _top(rng, "fir")
    x = _pick(rng, ["x", "din", "samp", "sample", "data_in"], used)
    y = _pick(rng, ["y", "dout", "filt", "result", "acc_out"], used)
    wy = wx + wc + clog2(n)
    ports = [f"input  wire [{wx - 1}:0] {x}", f"output reg  [{wy - 1}:0] {y}"]
    taps = [f"tap{i}" for i in range(n)]
    naive = _clocked(top, ports, [f"reg [{wx - 1}:0] {', '.join(taps)};"], taps + [y],
                     [f"{taps[0]} <= {x};"] + [f"{taps[i]} <= {taps[i - 1]};" for i in range(1, n)] +
                     [f"{y} <= " + " + ".join(f"{taps[i]} * {wc}'d{coef[i]}" for i in range(n)) + ";"])
    part = [f"part{i}" for i in range(1, n)]
    body = [f"xin <= {x};", f"{part[-1]} <= xin * {wc}'d{coef[n - 1]};"]
    for i in range(n - 2, 0, -1):
        body.append(f"{part[i - 1]} <= xin * {wc}'d{coef[i]} + {part[i]};")
    body.append(f"{y} <= xin * {wc}'d{coef[0]} + {part[0]};")
    ref = _clocked(top, ports, [f"reg [{wx - 1}:0] xin;", f"reg [{wy - 1}:0] {', '.join(part)};"],
                   ["xin"] + part + [y], body)
    return Item("fir", top, naive, ref, {"taps": n, "wx": wx, "wc": wc, "coef": coef}, True, 0)


def _leaf_op(rng: random.Random, w: int, names: list[str]) -> tuple[str, int, str]:
    """A first-level operation over fresh inputs: (expression, width, kind).

    Every expression is sized explicitly, so it means the same thing wherever it is used,
    and it evaluates to 0 when its inputs are 0 (so reset states line up after retiming).
    """
    a, b = names[0], names[1]
    kind = rng.choice(["mul", "add3", "absdiff", "max", "shl", "sq"])
    if kind == "mul":
        return f"({{{w}'d0, {a}}} * {{{w}'d0, {b}}})", 2 * w, kind
    if kind == "add3":
        return f"({{2'd0, {a}}} + {{2'd0, {b}}} + {{2'd0, {a} ^ {b}}})", w + 2, kind
    if kind == "absdiff":
        return f"(({a} > {b}) ? ({a} - {b}) : ({b} - {a}))", w, kind
    if kind == "max":
        return f"(({a} > {b}) ? {a} : {b})", w, kind
    if kind == "shl":
        return f"({{7'd0, {a}}} << {b}[2:0])", w + 7, kind
    return f"({{{w + 1}'d0, {a}}} * {{{w + 1}'d0, {a}}} + {{{w + 1}'d0, {b}}})", 2 * w + 1, kind


def _join_op(rng: random.Random, l: str, lw: int, r: str, rw: int) -> tuple[str, int, str]:
    """A second-level operation: (expression, width, kind). Evaluates to 0 when both sides are 0."""
    w = max(lw, rw)
    le, re_ = _zext(l, lw, w + 1), _zext(r, rw, w + 1)
    kind = rng.choice(["add", "sub", "lt", "max", "addxor"])
    if kind == "add":
        return f"({le} + {re_})", w + 1, kind
    if kind == "sub":
        return f"({le} - {re_})", w + 1, kind
    if kind == "lt":
        return f"({_zext(l, lw, w)} < {_zext(r, rw, w)})", 1, kind
    if kind == "max":
        return f"(({_zext(l, lw, w)} > {_zext(r, rw, w)}) ? {_zext(l, lw, w)} : {_zext(r, rw, w)})", w, kind
    return f"(({le} + {re_}) ^ ({le} >> 1))", w + 1, kind


def _two_level(rng: random.Random):
    """Expression G(H1(a, b), H2(c, d)), as the naive text and as the split form over `left`/`right`."""
    w = rng.randint(4, 7)
    names = [f"{n}{i}" for i, n in enumerate(rng.sample(DATA_NAMES, 4))]
    h1, w1, k1 = _leaf_op(rng, w, names[0:2])
    h2, w2, k2 = _leaf_op(rng, w, names[2:4])
    jr = random.Random(rng.random())
    state = jr.getstate()
    g_naive, wg, kg = _join_op(jr, h1, w1, h2, w2)
    jr.setstate(state)
    g_split, _, _ = _join_op(jr, "left", w1, "right", w2)
    return {"w": w, "names": names, "h1": h1, "w1": w1, "h2": h2, "w2": w2, "g_naive": g_naive,
            "g_split": g_split, "wg": wg, "kinds": {"width": w, "h1": k1, "h2": k2, "g": kg}}


def fam_retime(rng: random.Random) -> Item:
    """Two-stage pipeline with all the logic in one stage; registers can be moved, latency cannot change."""
    e = _two_level(rng)
    w, names, wg = e["w"], e["names"], e["wg"]
    where = rng.choice(["front", "back"])
    used = set(names)
    top = _top(rng, "stage2")
    y = _pick(rng, OUT_NAMES, used)
    ports = [f"input  wire [{w - 1}:0] {n}" for n in names] + [f"output reg  [{wg - 1}:0] {y}"]
    if where == "front":       # everything before the first register, second stage is a plain copy
        naive = _clocked(top, ports, [f"reg [{wg - 1}:0] mid;"], ["mid", y],
                         [f"mid <= {e['g_naive']};", f"{y} <= mid;"])
    else:                      # inputs registered first, everything before the output register
        regs = [f"{n}_q" for n in names]
        expr = e["g_naive"]
        for n in names:
            expr = expr.replace(n, f"{n}_q")
        naive = _clocked(top, ports, [f"reg [{w - 1}:0] {', '.join(regs)};"], regs + [y],
                         [f"{n}_q <= {n};" for n in names] + [f"{y} <= {expr};"])
    ref = _clocked(top, ports, [f"reg [{e['w1'] - 1}:0] left;", f"reg [{e['w2'] - 1}:0] right;"],
                   ["left", "right", y], [f"left <= {e['h1']};", f"right <= {e['h2']};", f"{y} <= {e['g_split']};"])
    return Item("retime", top, naive, ref, {**e["kinds"], "where": where}, True, 0)


def fam_pipeline(rng: random.Random) -> Item:
    """Single-register datapath that may be pipelined by exactly one extra stage."""
    e = _two_level(rng)
    w, names, wg = e["w"], e["names"], e["wg"]
    used = set(names)
    top = _top(rng, "datapath")
    y = _pick(rng, OUT_NAMES, used)
    ports = [f"input  wire [{w - 1}:0] {n}" for n in names] + [f"output reg  [{wg - 1}:0] {y}"]
    naive = _clocked(top, ports, [], [y], [f"{y} <= {e['g_naive']};"])
    ref = _clocked(top, ports, [f"reg [{e['w1'] - 1}:0] left;", f"reg [{e['w2'] - 1}:0] right;"],
                   ["left", "right", y], [f"left <= {e['h1']};", f"right <= {e['h2']};", f"{y} <= {e['g_split']};"])
    return Item("pipeline", top, naive, ref, e["kinds"], True, 1)


def fam_mac(rng: random.Random) -> Item:
    """Multiply-accumulate loop; one extra cycle of latency is allowed."""
    op = rng.choice(["mul", "muladd", "sqdiff"])
    wa = rng.randint(4, 7)
    wb = wa if op == "sqdiff" else rng.randint(4, 7)
    wacc = wa + wb + rng.randint(2, 5)
    used: set[str] = set()
    top = _top(rng, "mac")
    a, b = _pick(rng, DATA_NAMES, used), _pick(rng, DATA_NAMES, used)
    y = _pick(rng, ["acc", "total", "sum", "energy", "corr"], used)
    d = f"(({a} > {b}) ? ({a} - {b}) : ({b} - {a}))"
    term = {"mul": f"{a} * {b}", "muladd": f"{a} * {b} + {a}", "sqdiff": f"{d} * {d}"}[op]
    ports = [f"input  wire [{wa - 1}:0] {a}", f"input  wire [{wb - 1}:0] {b}", f"output reg  [{wacc - 1}:0] {y}"]
    naive = _clocked(top, ports, [], [y], [f"{y} <= {y} + {term};"])
    wt = wa + wb + 1
    ref = _clocked(top, ports, [f"reg [{wt - 1}:0] term;"], ["term", y], [f"term <= {term};", f"{y} <= {y} + term;"])
    return Item("mac", top, naive, ref, {"wa": wa, "wb": wb, "wacc": wacc, "op": op}, True, 1)


def fam_fsm_encode(rng: random.Random) -> Item:
    """Binary-encoded state machine with decoded, registered outputs."""
    n = rng.randint(6, 14)
    sw = clog2(n)
    ow = rng.randint(3, 6)
    used: set[str] = set()
    top = _top(rng, "fsm")
    ev = _pick(rng, ["ev", "sym", "cmd", "in_code", "req"], used)
    o = _pick(rng, OUT_NAMES, used)
    nxt = [[rng.randrange(n) for _ in range(4)] for _ in range(n)]
    outv = [rng.randrange(1 << ow) for _ in range(n)]
    outv[0] = 0
    ports = [f"input  wire [1:0] {ev}", f"output reg  [{ow - 1}:0] {o}"]
    body = ["case (state)"]
    for st in range(n):
        body.append(f"  {sw}'d{st}: begin")
        body.append(f"    case ({ev})")
        for e in range(4):
            body.append(f"      2'd{e}: state <= {sw}'d{nxt[st][e]};")
        body += ["    endcase", f"    {o} <= {ow}'d{outv[st]};", "  end"]
    body += [f"  default: begin state <= {sw}'d0; {o} <= {ow}'d0; end", "endcase"]
    naive = _clocked(top, ports, [f"reg [{sw - 1}:0] state;"], ["state", o], body)
    # one-hot: s[0] is the reset state, stored inverted so that an all-zero reset means "state 0"
    lines = [f"  wire [{n - 1}:0] cur = {{s[{n - 1}:1], ~s[0]}};"]
    for e in range(4):
        lines.append(f"  wire e{e} = ({ev} == 2'd{e});")
    nexts = []
    for t in range(n):
        terms = [f"(cur[{st}] & e{e})" for st in range(n) for e in range(4) if nxt[st][e] == t]
        nexts.append(" | ".join(terms) if terms else "1'b0")
    obits = []
    for b in range(ow):
        terms = [f"cur[{st}]" for st in range(n) if (outv[st] >> b) & 1]
        obits.append(" | ".join(terms) if terms else "1'b0")
    out = [f"module {top} (\n  input  wire clk,\n  input  wire rst,\n  " + ",\n  ".join(ports) + "\n);",
           f"  reg [{n - 1}:0] s;"] + lines
    out += ["  always @(posedge clk) begin", "    if (rst) begin", "      s <= 0;", f"      {o} <= 0;", "    end else begin"]
    out.append(f"      s[0] <= ~({nexts[0]});")
    out += [f"      s[{t}] <= {nexts[t]};" for t in range(1, n)]
    out += [f"      {o}[{b}] <= {obits[b]};" for b in range(ow)]
    out += ["    end", "  end", "endmodule"]
    return Item("fsm_encode", top, naive, "\n".join(out) + "\n", {"states": n, "out_width": ow}, True, 0)




FAMILIES = {
    "priority_encoder": fam_priority_encoder,
    "priority_mux": fam_priority_mux,
    "minmax": fam_minmax,
    "late_select": fam_late_select,
    "serial_shift": fam_serial_shift,
    "normalize": fam_normalize,
    "first_match": fam_first_match,
    "ripple_arith": fam_ripple_arith,
    "popcount": fam_popcount,
    "prefix_scan": fam_prefix_scan,
    "abs_diff": fam_abs_diff,
    "onehot_decode": fam_onehot_decode,
    "adder_chain": fam_adder_chain,
    "xor_network": fam_xor_network,
    "mod_const": fam_mod_const,
    "shift_add_mul": fam_shift_add_mul,
    "running_sum": fam_running_sum,
    "fir": fam_fir,
    "retime": fam_retime,
    "pipeline": fam_pipeline,
    "mac": fam_mac,
    "fsm_encode": fam_fsm_encode,
}
SEQUENTIAL = {"fir", "retime", "pipeline", "mac", "fsm_encode"}

# Families where synthesis (Yosys + ABC) already recovers the fast structure, so
# a rewrite gains little. Measured in data/survey.jsonl; kept as controls.
NO_HEADROOM = {"adder_chain", "onehot_decode", "priority_encoder", "priority_mux", "first_match", "late_select",
               "running_sum", "fsm_encode"}
HEADROOM = sorted(set(FAMILIES) - NO_HEADROOM)
