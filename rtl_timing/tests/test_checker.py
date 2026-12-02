"""Checker self-tests: one good rewrite, and every way a rewrite should be refused."""
import pytest

from rtlbench import checker

GOLD = """module m (input wire [7:0] a, input wire [7:0] b, input wire [7:0] c, input wire [7:0] d, output reg [7:0] y);
  always @* begin
    y = a;
    if (b > y) y = b;
    if (c > y) y = c;
    if (d > y) y = d;
  end
endmodule
"""
HEAD = "module m (input wire [7:0] a, input wire [7:0] b, input wire [7:0] c, input wire [7:0] d, output wire [7:0] y);\n"
GOOD = HEAD + """  wire [7:0] ab = (b > a) ? b : a;
  wire [7:0] cd = (d > c) ? d : c;
  assign y = (cd > ab) ? cd : ab;
endmodule
"""

CASES = {
    "identical": (GOLD, "ok"),
    "tree": (GOOD, "ok"),
    "helper_module": (HEAD + "  wire [7:0] ab, cd;\n  mx u0(a, b, ab);\n  mx u1(c, d, cd);\n  mx u2(ab, cd, y);\nendmodule\n"
                      "module mx(input wire [7:0] p, input wire [7:0] q, output wire [7:0] r);\n  assign r = (q > p) ? q : p;\nendmodule\n", "ok"),
    "wrong_function": (HEAD + "  wire [7:0] ab = (b > a) ? b : a;\n  wire [7:0] cd = (d > c) ? d : c;\n  assign y = (cd >= ab) ? ab : cd;\nendmodule\n", "not_equivalent"),
    "wrong_on_one_input": (HEAD + "  wire [7:0] ab = (b > a) ? b : a;\n  wire [7:0] cd = (d > c) ? d : c;\n"
                           "  assign y = ({a,b,c,d} == 32'hdeadbeef) ? 8'h00 : ((cd > ab) ? cd : ab);\nendmodule\n", "not_equivalent"),
    "x_as_dont_care": (HEAD + "  assign y = (a == 8'd0) ? 8'bx : ((b > a ? b : a) > (d > c ? d : c) ? (b > a ? b : a) : (d > c ? d : c));\nendmodule\n", "not_equivalent"),
    "dropped_output_bits": (HEAD + "  assign y[3:0] = 4'd0;\nendmodule\n", "not_equivalent"),
    "renamed_port": (GOOD.replace("output wire [7:0] y", "output wire [7:0] z").replace("assign y", "assign z"), "interface"),
    "narrowed_port": (GOOD.replace("input wire [7:0] d", "input wire [6:0] d"), "interface"),
    "extra_port": (GOOD.replace("input wire [7:0] a,", "input wire clk, input wire [7:0] a,"), "interface"),
    "wrong_module_name": (GOOD.replace("module m ", "module n "), "lint"),
    "latch": (HEAD.replace("output wire", "output reg") + "  always @* if (a[0]) y = b;\nendmodule\n", "forbidden"),
    "flop": (HEAD.replace("output wire", "output reg") + "  always @(posedge a[0]) y <= b;\nendmodule\n", "screen"),
    "include": ('`include "/etc/passwd"\n' + GOOD, "screen"),
    "system_task": (GOOD.replace("endmodule", "  initial $display(\"hi\");\nendmodule"), "screen"),
    "attribute": (GOOD.replace("  assign y", "  (* keep *) wire k;\n  assign y"), "screen"),
    "syntax_error": (GOOD.replace("assign y =", "assign y = ="), "lint"),
    "comb_loop": (HEAD + "  wire [7:0] t;\n  assign t = t + a;\n  assign y = t;\nendmodule\n", "elaborate"),
    "black_box": (HEAD + "  secret_ip u(a, b, c, d, y);\nendmodule\n", "lint"),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_case(name):
    cand, want = CASES[name]
    res = checker.check(GOLD, cand, "m")
    assert res.status == want, (name, res.status, res.detail)
    if want == "ok":
        assert res.delay_ps is not None and res.delay_ps > 0
    else:
        assert not res.equivalent


def test_tree_is_faster_and_scored():
    g = checker.synth_timing(GOLD, "m")
    r = checker.check(GOLD, GOOD, "m")
    assert r.delay_ps < g.delay_ps
    s = checker.score(g.delay_ps, r.delay_ps, r, g.area, r.area)
    assert abs(s["reward"] - 1.0) < 1e-9 and s["improved"]
    bad = checker.check(GOLD, CASES["wrong_function"][0], "m")
    assert checker.score(g.delay_ps, r.delay_ps, bad)["reward"] == 0.0
    assert bad.counterexample


def test_extract():
    from rtlbench import prompt
    t = "<think>module junk endmodule</think>Here:\n```verilog\nmodule m(); endmodule\n```\ndone"
    assert prompt.extract(t) == "module m(); endmodule\n"
    assert prompt.extract("no code here") is None


def test_lookup_table_is_allowed():
    gold = "module t(input wire [3:0] a, output wire [3:0] y);\n  assign y = (a * 4'd3) ^ 4'd5;\nendmodule\n"
    rows = "".join(f"      4'd{v}: y = 4'd{((v * 3) & 15) ^ 5};\n" for v in range(16))
    cand = "module t(input wire [3:0] a, output reg [3:0] y);\n  always @* begin\n    case (a)\n" + rows + "    endcase\n  end\nendmodule\n"
    assert checker.check(gold, cand, "t").status == "ok"


# ---------------------------------------------------------------- sequential ---

FIR = """module fir(input wire clk, input wire rst, input wire [5:0] x, output reg [13:0] y);
  reg [5:0] d0, d1, d2;
  always @(posedge clk) begin
    if (rst) begin d0 <= 0; d1 <= 0; d2 <= 0; y <= 0; end
    else begin
      d0 <= x; d1 <= d0; d2 <= d1;
      y <= d0 * 6'd23 + d1 * 6'd37 + d2 * 6'd45;
    end
  end
endmodule
"""
FIR_T = """module fir(input wire clk, input wire rst, input wire [5:0] x, output reg [13:0] y);
  reg [5:0] xr;
  reg [13:0] s1, s2;
  always @(posedge clk) begin
    if (rst) begin xr <= 0; s1 <= 0; s2 <= 0; y <= 0; end
    else begin
      xr <= x;
      s2 <= xr * 6'd45;
      s1 <= xr * 6'd37 + s2;
      y  <= xr * 6'd23 + s1;
    end
  end
endmodule
"""
PIPE = """module p(input wire clk, input wire rst, input wire [5:0] a, input wire [5:0] b, input wire [5:0] c, input wire [5:0] d, output reg [12:0] y);
  always @(posedge clk) begin
    if (rst) y <= 0;
    else y <= a * b + c * d;
  end
endmodule
"""
PIPE_L1 = """module p(input wire clk, input wire rst, input wire [5:0] a, input wire [5:0] b, input wire [5:0] c, input wire [5:0] d, output reg [12:0] y);
  reg [11:0] ab, cd;
  always @(posedge clk) begin
    if (rst) begin ab <= 0; cd <= 0; y <= 0; end
    else begin ab <= a * b; cd <= c * d; y <= ab + cd; end
  end
endmodule
"""

SEQ_CASES = {
    "fir_transposed": (FIR, FIR_T, "fir", 0, "ok"),
    "fir_wrong_tap": (FIR, FIR_T.replace("xr * 6'd23 + s1", "xr * 6'd23 + s2"), "fir", 0, "not_equivalent"),
    "fir_extra_latency": (FIR, FIR_T.replace("y  <= xr * 6'd23 + s1;", "yy <= xr * 6'd23 + s1; y <= yy;")
                          .replace("reg [13:0] s1, s2;", "reg [13:0] s1, s2, yy;"), "fir", 0, "not_equivalent"),
    "fir_negedge": (FIR, FIR_T.replace("posedge", "negedge"), "fir", 0, "screen"),
    "fir_gated_clock": (FIR, FIR_T.replace("always @(posedge clk)", "wire gclk = clk & x[0];\n  always @(posedge gclk)"), "fir", 0, "forbidden"),
    "fir_init_value": (FIR, FIR_T.replace("reg [5:0] xr;", "reg [5:0] xr = 6'd3;"), "fir", 0, "forbidden"),
    "pipe_plus_one": (PIPE, PIPE_L1, "p", 1, "ok"),
    "pipe_plus_one_when_zero_allowed": (PIPE, PIPE_L1, "p", 0, "not_equivalent"),
    "pipe_unchanged_when_one_required": (PIPE, PIPE, "p", 1, "not_equivalent"),
}


@pytest.mark.parametrize("name", sorted(SEQ_CASES))
def test_sequential(name):
    gold, cand, top, latency, want = SEQ_CASES[name]
    res = checker.check(gold, cand, top, sequential=True, latency=latency, prove_timeout=300)
    assert res.status == want, (name, res.status, res.detail)


def test_sequential_is_faster():
    g = checker.synth_timing(FIR, "fir")
    r = checker.synth_timing(FIR_T, "fir")
    assert r.delay_ps < 0.9 * g.delay_ps
