#!/usr/bin/env bash
# Assemble the Space as it would be uploaded: release/space/ (not part of the repository).
#   bash demo/build_space.sh        # from the project folder, after `python demo/build_data.py`
set -euo pipefail
cd "$(dirname "$0")/.."
S=release/space
rm -rf "$S"; mkdir -p "$S/rtlbench"
cp release/WRITEUP_DRAFT.md demo/static/writeup.md
cp -r demo/static "$S/static"
cp demo/server.py demo/Dockerfile setup.sh "$S/"
cp demo/SPACE_README.md "$S/README.md"
cp rtlbench/__init__.py rtlbench/checker.py rtlbench/tools.py rtlbench/prompt.py "$S/rtlbench/"
du -sh "$S" | cut -f1; find "$S" -type f | wc -l
