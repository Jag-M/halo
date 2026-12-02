"""Paths and subprocess helpers for the open-source EDA tools."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(os.environ.get("RTLBENCH_TOOLS", ROOT / "tools"))
BIN = TOOLS / "oss-cad-suite" / "bin"
LIB = Path(os.environ.get(
    "RTLBENCH_LIB", TOOLS / "pdk" / "sky130_fd_sc_hd__tt_025C_1v80.lib"))

YOSYS = str(BIN / "yosys")
ABC = str(BIN / "yosys-abc")


class ToolTimeout(Exception):
    pass


def run(cmd: list[str], cwd: str | Path, timeout: float) -> tuple[int, str]:
    """Run a tool, returning (exit code, combined output). Raises ToolTimeout."""
    env = dict(os.environ)
    env["PATH"] = f"{BIN}:{env.get('PATH', '')}"
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=timeout, text=True,
                           errors="replace")
    except subprocess.TimeoutExpired as e:
        raise ToolTimeout(" ".join(cmd[:2])) from e
    return p.returncode, p.stdout


def yosys(script: str, cwd: str | Path, timeout: float) -> tuple[int, str]:
    path = Path(cwd) / "run.ys"
    path.write_text(script)
    return run([YOSYS, "-q", "-T", "-l", "yosys.log", "-s", "run.ys"], cwd, timeout)
