"use strict";
const NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);
const el = (tag, attrs = {}, text) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
};
const svg = (tag, attrs = {}, text) => {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
};
const pct = (v) => v.toFixed(1) + "%";
const num = (v) => Math.round(v).toLocaleString("en-US");

/* ---------- stat tiles ---------- */
function tiles(h) {
  const items = [
    ["Eval tasks proven faster", pct(h.tuned), `base model ${pct(h.base)}`, `+${(h.tuned - h.base).toFixed(1)} points`, `${h.items} unseen tasks, 3 seeds`],
    ["Blind tasks proven faster", pct(h.blind_tuned), `base model ${pct(h.blind_base)}`, `+${(h.blind_tuned - h.blind_base).toFixed(1)} points`, `${h.blind_items} new tasks used for no decision`],
    ["Violated clock targets closed", pct(h.closure_tuned), `base model ${pct(h.closure_base)}`, `+${(h.closure_tuned - h.closure_base).toFixed(1)} points`, "period 10% tighter than the original meets; blind tasks"],
    ["General ability kept", pct(h.general_tuned), `base model ${pct(h.general_base)}`, null, "564 questions: MMLU, GSM8K, HumanEval"],
  ];
  for (const [label, value, base, delta, note] of items) {
    const t = el("div", { class: "tile card" });
    t.append(el("div", { class: "label" }, label), el("div", { class: "value" }, value));
    const d = el("div", { class: "delta" });
    if (delta) { d.append(el("b", {}, delta), document.createTextNode(" over the " + base)); } else d.textContent = base;
    t.append(d, el("div", { class: "delta" }, note));
    $("tiles").append(t);
  }
}

/* ---------- shared chart pieces ---------- */
function tooltipFor(host) {
  const tip = el("div", { class: "tooltip", role: "status" });
  host.append(tip);
  return {
    show(title, rows, x, y) {
      tip.replaceChildren(el("div", { class: "title" }, title));
      for (const [color, name, value] of rows) {
        const r = el("div", { class: "row" });
        const k = el("span", { class: "k" }); k.style.background = color;
        r.append(k, el("span", {}, name), el("b", {}, value));
        tip.append(r);
      }
      tip.classList.add("on");
      const w = host.clientWidth, tw = tip.offsetWidth;
      tip.style.left = Math.max(0, Math.min(w - tw, x + 14 + tw > w ? x - tw - 14 : x + 14)) + "px";
      tip.style.top = Math.max(0, y - tip.offsetHeight - 10) + "px";
    },
    hide() { tip.classList.remove("on"); },
  };
}
function legend(host, entries, shape) {
  for (const [color, name] of entries) {
    const s = el("span");
    const k = el("span", { class: "key " + shape }); k.style.background = color;
    s.append(k, document.createTextNode(name));
    host.append(s);
  }
}
function table(host, head, rows) {
  const t = el("table"), tr = el("tr");
  head.forEach((h, i) => tr.append(el("th", i ? { class: "num" } : {}, h)));
  t.append(tr);
  for (const r of rows) {
    const row = el("tr");
    r.forEach((c, i) => row.append(el("td", i ? { class: "num" } : {}, c)));
    t.append(row);
  }
  host.append(t);
}
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/* ---------- chart 1: rate after each training step (two lines) ---------- */
function runsChart(runs) {
  const host = $("runs-chart"), W = 960, H = 330, m = { l: 46, r: 150, t: 14, b: 40 };
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": "Line chart: proven-faster rate on the eval set and on the development set after each training step" });
  const x = (i) => m.l + (i * (W - m.l - m.r)) / (runs.length - 1), y = (v) => m.t + ((100 - v) * (H - m.t - m.b)) / 100;
  for (const t of [0, 25, 50, 75, 100]) {
    s.append(svg("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: t ? "var(--grid)" : "var(--axis)", "stroke-width": 1 }));
    s.append(svg("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end", class: "tick" }, t + "%"));
  }
  runs.forEach((r, i) => s.append(svg("text", { x: x(i), y: H - m.b + 20, "text-anchor": "middle" }, r.short)));
  const series = [["eval", "Eval set (279 tasks)", "var(--series-1)"], ["dev", "Development set (143 tasks)", "var(--series-2)"]];
  legend($("runs-legend"), series.map((q) => [q[2], q[1]]), "line");
  const ends = [];
  for (const [key, name, color] of series) {
    s.append(svg("polyline", { points: runs.map((r, i) => `${x(i)},${y(r[key])}`).join(" "), fill: "none", stroke: color,
      "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    runs.forEach((r, i) => s.append(svg("circle", { cx: x(i), cy: y(r[key]), r: 4, fill: color, stroke: "var(--surface-1)", "stroke-width": 2 })));
    ends.push({ name: name.split(" (")[0], value: runs[runs.length - 1][key], at: y(runs[runs.length - 1][key]) });
  }
  // end labels: when the two lines finish close together, move the labels apart and tie each to its line
  ends.sort((a, b) => a.at - b.at);
  const gap = 34, mid = (ends[0].at + ends[1].at) / 2;
  const pos = ends[1].at - ends[0].at < gap ? [mid - gap / 2, mid + gap / 2] : [ends[0].at, ends[1].at];
  ends.forEach((e, i) => {
    const lx = W - m.r + 22;
    s.append(svg("line", { x1: W - m.r + 6, y1: e.at, x2: lx - 4, y2: pos[i], stroke: "var(--axis)", "stroke-width": 1 }));
    s.append(svg("text", { x: lx, y: pos[i] - 2, class: "strong" }, pct(e.value)));
    s.append(svg("text", { x: lx, y: pos[i] + 12 }, e.name));
  });
  const cross = svg("line", { y1: m.t, y2: H - m.b, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" });
  s.append(cross);
  const tip = tooltipFor(host), band = (W - m.l - m.r) / (runs.length - 1);
  const show = (i) => {
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    const k = host.clientWidth / W, r = runs[i];
    tip.show(r.label + (r.rows ? `, ${num(r.rows)} training rows` : ""),
      series.map((q) => [css(q[2].slice(4, -1)), q[1].split(" (")[0], pct(r[q[0]])]), x(i) * k, Math.min(y(r.eval), y(r.dev)) * k);
  };
  runs.forEach((r, i) => {
    const hit = svg("rect", { x: x(i) - band / 2, y: m.t, width: band, height: H - m.t - m.b + 30, fill: "transparent", class: "hit",
      tabindex: 0, role: "img", "aria-label": `${r.label}: eval set ${pct(r.eval)}, development set ${pct(r.dev)}` });
    hit.addEventListener("pointermove", () => show(i));
    hit.addEventListener("focus", () => show(i));
    hit.addEventListener("pointerleave", () => { tip.hide(); cross.setAttribute("visibility", "hidden"); });
    hit.addEventListener("blur", () => { tip.hide(); cross.setAttribute("visibility", "hidden"); });
    s.append(hit);
  });
  host.prepend(s);
  table($("runs-table"), ["Run", "Training rows", "Eval set", "Development set", "General ability"],
    runs.map((r) => [r.label, r.rows ? num(r.rows) : "", pct(r.eval), pct(r.dev) + (r.dev_seeds < 3 ? " (2 seeds)" : ""), pct(r.general)]));
}

/* ---------- chart 2: before and after by family (dumbbell) ---------- */
function familyChart(fams) {
  const host = $("fam-chart"), W = 960, row = 27, m = { l: 140, r: 64, t: 8, b: 30 }, H = m.t + m.b + row * fams.length;
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": "Dumbbell chart: base and tuned proven-faster rate for each of 14 circuit families" });
  const x = (v) => m.l + (v * (W - m.l - m.r)) / 100;
  for (const t of [0, 25, 50, 75, 100]) {
    s.append(svg("line", { x1: x(t), x2: x(t), y1: m.t, y2: H - m.b, stroke: t ? "var(--grid)" : "var(--axis)", "stroke-width": 1 }));
    s.append(svg("text", { x: x(t), y: H - m.b + 18, "text-anchor": "middle", class: "tick" }, t + "%"));
  }
  legend($("fam-legend"), [["var(--ramp-before)", "Base model"], ["var(--ramp-after)", "Tuned model"]], "dot");
  const tip = tooltipFor(host);
  fams.forEach((f, i) => {
    const cy = m.t + row * i + row / 2;
    s.append(svg("text", { x: m.l - 12, y: cy + 4, "text-anchor": "end" }, `${f.family} (${f.n})`));
    s.append(svg("line", { x1: x(f.base), x2: x(f.tuned), y1: cy, y2: cy, stroke: "var(--axis)", "stroke-width": 2, "stroke-linecap": "round" }));
    s.append(svg("circle", { cx: x(f.base), cy, r: 5, fill: "var(--ramp-before)", stroke: "var(--surface-1)", "stroke-width": 2 }));
    s.append(svg("circle", { cx: x(f.tuned), cy, r: 5, fill: "var(--ramp-after)", stroke: "var(--surface-1)", "stroke-width": 2 }));
    s.append(svg("text", { x: x(f.tuned) + 12, y: cy + 4, class: "strong" }, Math.round(f.tuned) + "%"));
    const hit = svg("rect", { x: 0, y: cy - row / 2, width: W, height: row, fill: "transparent", class: "hit", tabindex: 0, role: "img",
      "aria-label": `${f.family}: base ${pct(f.base)}, tuned ${pct(f.tuned)}, ${f.n} tasks` });
    const show = () => { const k = host.clientWidth / W;
      tip.show(`${f.family} (${f.tier}, ${f.n} tasks)`, [[css("--ramp-before"), "Base model", pct(f.base)], [css("--ramp-after"), "Tuned model", pct(f.tuned)]],
        x(f.tuned) * k - 60, cy * k); };
    hit.addEventListener("pointermove", show); hit.addEventListener("focus", show);
    hit.addEventListener("pointerleave", tip.hide); hit.addEventListener("blur", tip.hide);
    s.append(hit);
  });
  host.prepend(s);
  table($("fam-table"), ["Family", "Tier", "Tasks", "Base model", "Tuned model"], fams.map((f) => [f.family, f.tier, String(f.n), pct(f.base), pct(f.tuned)]));
}

/* ---------- chart 3: closing a clock target the original misses (dumbbell with a reference tick) ---------- */
const SHORT = { tight10: "10% tighter", tight25: "25% tighter", tight40: "40% tighter", ref5: "Within 5% of the reference" };
function closureChart(clo) {
  $("clo-n").textContent = `${clo.sets.blind.n} blind`;
  const rows = clo.sets.blind.rows, host = $("clo-chart"), W = 960, row = 34, m = { l: 190, r: 64, t: 8, b: 30 }, H = m.t + m.b + row * rows.length;
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": "Dumbbell chart: share of blind tasks whose clock target is closed by the base and the tuned model, for four targets" });
  const x = (v) => m.l + (v * (W - m.l - m.r)) / 100;
  for (const t of [0, 25, 50, 75, 100]) {
    s.append(svg("line", { x1: x(t), x2: x(t), y1: m.t, y2: H - m.b, stroke: t ? "var(--grid)" : "var(--axis)", "stroke-width": 1 }));
    s.append(svg("text", { x: x(t), y: H - m.b + 18, "text-anchor": "middle", class: "tick" }, t + "%"));
  }
  legend($("clo-legend"), [["var(--ramp-before)", "Base model"], ["var(--ramp-after)", "Tuned model"]], "dot");
  legend($("clo-legend"), [["var(--text-secondary)", "Reference rewrite fits"]], "tick");
  const tip = tooltipFor(host);
  rows.forEach((r, i) => {
    const cy = m.t + row * i + row / 2;
    s.append(svg("text", { x: m.l - 12, y: cy + 4, "text-anchor": "end" }, SHORT[r.key]));
    s.append(svg("line", { x1: x(r.base), x2: x(r.tuned), y1: cy, y2: cy, stroke: "var(--axis)", "stroke-width": 2, "stroke-linecap": "round" }));
    s.append(svg("line", { x1: x(r.reference), x2: x(r.reference), y1: cy - 9, y2: cy + 9, stroke: "var(--text-secondary)", "stroke-width": 2, "stroke-linecap": "round" }));
    s.append(svg("circle", { cx: x(r.base), cy, r: 5, fill: "var(--ramp-before)", stroke: "var(--surface-1)", "stroke-width": 2 }));
    s.append(svg("circle", { cx: x(r.tuned), cy, r: 5, fill: "var(--ramp-after)", stroke: "var(--surface-1)", "stroke-width": 2 }));
    const near = Math.abs(r.reference - r.tuned) < 9;      // keep the value clear of the reference tick
    s.append(svg("text", { x: x(r.tuned) + (near ? -12 : 12), y: cy + 4, class: "strong", "text-anchor": near ? "end" : "start" }, Math.round(r.tuned) + "%"));
    const hit = svg("rect", { x: 0, y: cy - row / 2, width: W, height: row, fill: "transparent", class: "hit", tabindex: 0, role: "img",
      "aria-label": `${SHORT[r.key]}: base ${pct(r.base)}, tuned ${pct(r.tuned)}, reference rewrite ${pct(r.reference)}` });
    const show = () => { const k = host.clientWidth / W;
      tip.show("Period " + clo.targets[i].label, [[css("--ramp-before"), "Base model", pct(r.base)], [css("--ramp-after"), "Tuned model", pct(r.tuned)],
        [css("--text-secondary"), "Reference rewrite", pct(r.reference)]], x(r.tuned) * k - 80, cy * k); };
    hit.addEventListener("pointermove", show); hit.addEventListener("focus", show);
    hit.addEventListener("pointerleave", tip.hide); hit.addEventListener("blur", tip.hide);
    s.append(hit);
  });
  host.prepend(s);
  const e = clo.sets.eval.rows;
  table($("clo-table"), ["Required period", `Base, blind (${clo.sets.blind.n})`, "Tuned, blind", "Reference, blind", `Base, eval (${clo.sets.eval.n})`, "Tuned, eval", "Reference, eval"],
    rows.map((r, i) => [clo.targets[i].label, pct(r.base), pct(r.tuned), pct(r.reference), pct(e[i].base), pct(e[i].tuned), pct(e[i].reference)]));
}

/* ---------- examples ---------- */
const PERIOD = { tight10: (it) => 0.90 * it.naive_delay, tight25: (it) => 0.75 * it.naive_delay, tight40: (it) => 0.60 * it.naive_delay, ref5: (it) => 1.05 * it.ref_delay };
function slackLine(host, delay, period, valid) {
  const d = el("div", { class: "slack" });
  if (!valid) d.append(document.createTextNode("Not a valid rewrite, so it cannot close the target"));
  else if (delay <= period) d.append(badge("good", `Meets the target with ${num(period - delay)} ps of slack`));
  else d.append(badge("warn", `Misses the target by ${num(delay - period)} ps`));
  host.append(d);
}
const VERDICT = {
  not_equivalent: ["bad", "Wrong function: the proof found a difference"], lint: ["bad", "Does not compile"],
  elaborate: ["bad", "Does not elaborate"], interface: ["bad", "Ports changed"], screen: ["bad", "Uses a construct that is not allowed"],
  forbidden: ["bad", "Uses a construct that is not allowed"], no_code: ["bad", "No module in the answer"],
  unproven: ["warn", "The proof did not finish"], timeout: ["warn", "A tool ran out of time"], synth: ["bad", "Synthesis failed"],
};
function badge(kind, text) {
  const b = el("span", { class: "badge " + kind });
  b.append(el("span", { class: "ico", "aria-hidden": "true" }, kind === "good" ? "✓" : kind === "bad" ? "✕" : "!"), document.createTextNode(text));
  return b;
}
function verdict(host, a, naiveDelay) {
  host.replaceChildren();
  if (a.status === "ok" && a.proven_faster) {
    host.append(badge("good", "Proven equivalent and faster"), el("div", {}, `${num(a.delay_ps)} ps, ${(naiveDelay / a.delay_ps).toFixed(2)}x faster than the original`));
  } else if (a.status === "ok") {
    host.append(badge("warn", "Proven equivalent, not at least 2% faster"), el("div", {}, `${num(a.delay_ps)} ps against the original's ${num(naiveDelay)} ps`));
  } else {
    const [kind, text] = VERDICT[a.status] || ["bad", a.status];
    host.append(badge(kind, text));
  }
}
let current = null;
async function showItem(id) {
  const it = await (await fetch(`items/${id}.json`, { cache: "no-cache" })).json();
  current = it;
  $("c-orig").textContent = it.naive; $("c-base").textContent = it.base.text; $("c-tuned").textContent = it.tuned.text;
  $("m-orig").replaceChildren(el("div", {}, `${it.family}, ${it.sequential ? "clocked" + (it.latency ? `, pipeline by ${it.latency} stage` : ", same latency") : "combinational"}`),
    el("div", {}, `${num(it.naive_delay)} ps; the hidden reference rewrite reaches ${num(it.ref_delay)} ps`));
  verdict($("m-base"), it.base, it.naive_delay); verdict($("m-tuned"), it.tuned, it.naive_delay);
  const period = PERIOD[$("f-target").value](it);
  $("m-orig").append(el("div", { class: "slack" }, `Clock target ${num(period)} ps: `));
  $("m-orig").lastChild.append(badge("bad", `misses it by ${num(it.naive_delay - period)} ps`));
  slackLine($("m-base"), it.base.delay_ps, period, it.base.status === "ok");
  slackLine($("m-tuned"), it.tuned.delay_ps, period, it.tuned.status === "ok");
}
function gallery(index, targets) {
  const fam = $("f-family"), out = $("f-outcome"), task = $("f-task"), target = $("f-target");
  targets.forEach((t) => target.append(el("option", { value: t.key }, t.label)));
  target.addEventListener("change", () => { if (current) showItem(current.id); });
  fam.append(el("option", { value: "" }, "All families"));
  [...new Set(index.map((i) => i.family))].sort().forEach((f) => fam.append(el("option", { value: f }, f)));
  const refill = () => {
    const rows = index.filter((i) => (!fam.value || i.family === fam.value) &&
      (out.value === "all" || (out.value === "gain" && !i.base && i.tuned) || (out.value === "win" && i.tuned) || (out.value === "lose" && !i.tuned)));
    task.replaceChildren();
    rows.forEach((i) => task.append(el("option", { value: i.id }, `${i.family}: ${i.top}${i.speedup ? ` (${i.speedup}x)` : ""}`)));
    if (rows.length) showItem(rows[0].id);
  };
  fam.addEventListener("change", refill); out.addEventListener("change", refill);
  task.addEventListener("change", () => showItem(task.value));
  out.value = "gain";
  refill();
  $("to-check").addEventListener("click", () => {
    if (!current) return;
    $("t-orig").value = current.naive; $("t-rew").value = current.tuned.text; $("t-lat").value = current.latency || 0;
    $("check").scrollIntoView();
  });
}

/* ---------- live check ---------- */
async function checker() {
  let live = false;
  try { live = (await fetch("api/health")).ok; } catch (e) { live = false; }
  if (!live) { $("check-live").hidden = true; $("check-offline").hidden = false; $("to-check").hidden = true; return; }
  $("run-check").addEventListener("click", async () => {
    const btn = $("run-check"), box = $("check-result");
    btn.disabled = true; $("check-wait").textContent = "Proving and timing…"; box.hidden = true;
    let r;
    try {
      const res = await fetch("api/check", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ original: $("t-orig").value, rewrite: $("t-rew").value, latency: Number($("t-lat").value) || 0,
          period_ps: Number($("t-period").value) || null }) });
      r = await res.json();
    } catch (e) { r = { status: "error", message: "The checker could not be reached." }; }
    btn.disabled = false; $("check-wait").textContent = "";
    box.replaceChildren(); box.hidden = false;
    const kind = r.status === "ok" ? (r.faster ? "good" : "warn") : (r.status === "unproven" || r.status === "busy" || r.status === "timeout" ? "warn" : "bad");
    box.append(badge(kind, r.message || r.status));
    const dl = el("dl");
    const add = (k, v) => { if (v !== undefined && v !== null && v !== "") dl.append(el("dt", {}, k), el("dd", {}, v)); };
    if (r.original_delay_ps) add("Original", `${num(r.original_delay_ps)} ps, area ${num(r.original_area)}`);
    if (r.rewrite_delay_ps) add("Rewrite", `${num(r.rewrite_delay_ps)} ps, area ${num(r.rewrite_area)}`);
    if (r.speedup) add("Speed-up", `${r.speedup.toFixed(2)}x`);
    if (r.period_ps) {
      const say = (s) => (s >= 0 ? `meets it with ${num(s)} ps of slack` : `misses it by ${num(-s)} ps`);
      add("Clock period", `${num(r.period_ps)} ps`);
      if (r.original_slack_ps !== undefined) add("Original", say(r.original_slack_ps));
      if (r.rewrite_slack_ps !== undefined) add("Rewrite", r.status === "ok" ? say(r.rewrite_slack_ps) : "not proven equivalent, so it cannot close the target");
    }
    if (r.top) add("Checked as", `${r.top}, ${r.sequential ? "clocked, proof from reset" + (r.latency ? `, ${r.latency} added stage(s)` : "") : "combinational"}`);
    if (r.detail) add("Detail", r.detail);
    if (r.counterexample) { const pre = el("pre", {}, r.counterexample); const dd = el("dd"); dd.append(pre); dl.append(el("dt", {}, "Counterexample"), dd); }
    if (r.seconds) add("Time", `${r.seconds} s`);
    box.append(dl);
    if (r.closes !== undefined) { const c = el("div", { class: "slack" }); c.append(badge(r.closes ? "good" : "warn", r.closes ? "Closes the clock target" : "Does not close the clock target")); box.insertBefore(c, dl); }
  });
}

/* ---------- writeup: a small Markdown renderer for our own file ---------- */
function markdown(src) {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const inline = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<em>$2</em>").replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2">$1</a>');
  const lines = src.split("\n"), out = [];
  let i = 0;
  while (i < lines.length) {
    const l = lines[i];
    if (/^```/.test(l)) { const buf = []; i++; while (i < lines.length && !/^```/.test(lines[i])) buf.push(lines[i++]); i++;
      out.push(`<pre><code>${esc(buf.join("\n"))}</code></pre>`); continue; }
    const h = /^(#{1,3}) (.*)/.exec(l);
    if (h) { out.push(`<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`); i++; continue; }
    if (/^\|/.test(l)) { const rows = []; while (i < lines.length && /^\|/.test(lines[i])) rows.push(lines[i++]);
      const cells = (r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      out.push("<table><tr>" + cells(rows[0]).map((c) => `<th>${inline(c)}</th>`).join("") + "</tr>" +
        rows.slice(2).map((r) => "<tr>" + cells(r).map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>").join("") + "</table>"); continue; }
    const li = /^(\d+\.|-) (.*)/.exec(l);
    if (li) { const tag = li[1] === "-" ? "ul" : "ol", items = [];      // one level of nested bullets is supported
      while (i < lines.length) { const mm = /^(\d+\.|-) (.*)/.exec(lines[i]), sub = /^ {2,}- (.*)/.exec(lines[i]);
        if (mm) { items.push({ text: mm[2], sub: [] }); i++; }
        else if (sub && items.length) { items[items.length - 1].sub.push(sub[1]); i++; }
        else if (/^ {2,}\S/.test(lines[i]) && items.length) { const it = items[items.length - 1];
          if (it.sub.length) it.sub[it.sub.length - 1] += " " + lines[i].trim(); else it.text += " " + lines[i].trim(); i++; }
        else break; }
      out.push(`<${tag}>` + items.map((t) => `<li>${inline(t.text)}${t.sub.length ? "<ul>" + t.sub.map((x) => `<li>${inline(x)}</li>`).join("") + "</ul>" : ""}</li>`).join("") + `</${tag}>`); continue; }
    if (!l.trim()) { i++; continue; }
    const p = []; while (i < lines.length && lines[i].trim() && !/^(#{1,3} |```|\||(\d+\.|-) )/.test(lines[i])) p.push(lines[i++]);
    out.push(`<p>${inline(p.join(" "))}</p>`);
  }
  return out.join("\n");
}

(async function main() {
  const data = await (await fetch("data.json", { cache: "no-cache" })).json();
  tiles(data.headline); runsChart(data.runs); familyChart(data.families); closureChart(data.closure); gallery(data.index, data.closure.targets); checker();
  $("writeup-body").innerHTML = markdown(await (await fetch("writeup.md", { cache: "no-cache" })).text());
})();
