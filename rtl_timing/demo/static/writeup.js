// Renders writeup.md into the page.
function markdown(src) {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const inline = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<em>$2</em>").replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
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
  document.getElementById("writeup-body").innerHTML = markdown(await (await fetch("writeup.md", { cache: "no-cache" })).text());
})();
