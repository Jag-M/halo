"""The task prompt and answer extraction."""
from __future__ import annotations

import re

SYSTEM = "You are an expert digital design engineer who optimizes RTL for timing."

TASK = """The Verilog module below is functionally correct, but its critical path is too long.

Rewrite it so the longest combinational path is as short as possible after synthesis
(Yosys + ABC, Sky130 high-density standard cells).

Rules:
- Keep the module name and every port exactly as they are (names, widths, directions).
- The module must stay purely combinational.
- The function must be identical for every input. It is checked by a formal equivalence proof, not by tests.
- Use plain synthesizable Verilog. No includes, system tasks, or attributes.

Reply with the complete rewritten module in one ```verilog code block.

```verilog
{naive}```"""


SEQ_TASK = """The clocked Verilog module below is functionally correct, but its longest path between registers is too slow.

Rewrite it so the longest combinational path (register to register, input to register, register to output)
is as short as possible after synthesis (Yosys + ABC, Sky130 high-density standard cells).

Rules:
- Keep the module name and every port exactly as they are (names, widths, directions).
- One clock, `clk`, rising edge only. `rst` is a synchronous, active-high reset. No latches, no gated or
  derived clocks, no register initial values.
- {timing_rule}
- The behaviour is checked by a formal sequential equivalence proof from reset, not by tests.
- Use plain synthesizable Verilog. No includes, system tasks, or attributes.

Reply with the complete rewritten module in one ```verilog code block.

```verilog
{naive}```"""

SAME_LATENCY = ("Latency must not change: after reset, every output must match the original cycle for cycle. "
                "You may move, add, remove or re-encode registers as long as that holds.")
ADD_LATENCY = ("Add exactly {n} cycle{s} of latency: after reset, every output must equal what the original "
               "produced {n} cycle{s} earlier. Reset is asserted once, at the start.")


def build(naive: str, no_think: bool = False, sequential: bool = False, latency: int = 0,
          report: str = "") -> list[dict]:
    if sequential:
        rule = ADD_LATENCY.format(n=latency, s="" if latency == 1 else "s") if latency else SAME_LATENCY
        user = SEQ_TASK.format(naive=naive, timing_rule=rule)
    else:
        user = TASK.format(naive=naive)
    if report:
        user += "\n\n" + report
    if no_think:
        user += "\n/no_think"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def extract(text: str) -> str | None:
    """The last fenced Verilog block, else the last module...endmodule span."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    blocks = re.findall(r"```(?:systemverilog|verilog|sv|v)?[ \t]*\n(.*?)```", text, flags=re.S | re.I)
    blocks = [b for b in blocks if "module" in b and "endmodule" in b]
    if blocks:
        return blocks[-1].strip() + "\n"
    spans = re.findall(r"\bmodule\b.*\bendmodule\b", text, flags=re.S)
    return spans[-1].strip() + "\n" if spans else None
