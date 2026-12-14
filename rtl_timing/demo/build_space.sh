#!/usr/bin/env bash
# Assemble the Space as it would be uploaded (not part of the repository), after `python demo/build_data.py`:
#   bash demo/build_space.sh          release/space/         a Docker Space: the page with the live checker
#   bash demo/build_space.sh static   release/space-static/  a static Space: the same page without the checker
set -euo pipefail
cd "$(dirname "$0")/.."
S=release/space
rm -rf "$S"; mkdir -p "$S/rtlbench"
# demo/static/writeup.md is a link to release/WRITEUP_DRAFT.md, so the local page always shows the current draft
[ -f release/WRITEUP_DRAFT.md ] && ln -sfn ../../release/WRITEUP_DRAFT.md demo/static/writeup.md
cp -rL demo/static "$S/static"
cp demo/server.py demo/Dockerfile setup.sh "$S/"
cp demo/SPACE_README.md "$S/README.md"
cp rtlbench/__init__.py rtlbench/checker.py rtlbench/tools.py rtlbench/prompt.py "$S/rtlbench/"
if [ "${1:-}" = static ]; then
  T=release/space-static
  rm -rf "$T"; cp -r "$S/static" "$T"
  sed -e 's/^sdk: docker$/sdk: static/' -e '/^app_port: /d' demo/SPACE_README.md \
    | sed 's/, and a live checker that$/. A live checker that/; s/^proves a pasted rewrite equivalent and times it\. The model itself does not run here\.$/proves a pasted rewrite equivalent and times it runs when the page is served from the repository. The model itself does not run here./' > "$T/README.md"
  rm -f "$T/writeup.html" "$T/writeup.js" "$T/writeup.md"
  # the writeup is a page of its own: a second static Space whose index is demo/static/writeup.html
  W=release/space-writeup
  rm -rf "$W"; mkdir -p "$W"
  cp demo/static/writeup.html "$W/index.html"; cp demo/static/writeup.js demo/static/style.css "$W/"
  cp -L demo/static/writeup.md "$W/writeup.md"
  printf -- '---\ntitle: A 14B model that closes chip timing\nemoji: ⏱\ncolorFrom: blue\ncolorTo: indigo\nsdk: static\npinned: false\nlicense: apache-2.0\n---\n\nWriteup: Ministral 3 14B post-trained with Halo to rewrite a Verilog circuit that violates design timing into\none that is faster, formally proven to behave exactly like the original. Made for the White Circle Halo Competition.\n' > "$W/README.md"
  S=$T
fi
du -sh "$S" | cut -f1; find "$S" -type f | wc -l
