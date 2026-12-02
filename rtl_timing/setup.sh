#!/usr/bin/env bash
# Install the checker's tools: prebuilt binaries only, nothing compiled (about 2 minutes).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tools/pdk
OSS_TAG=${OSS_TAG:-2026-12-01}
if [ ! -x tools/oss-cad-suite/bin/yosys ]; then
  curl -fsSL -o tools/oss.tgz "https://github.com/YosysHQ/oss-cad-suite-build/releases/download/${OSS_TAG}/oss-cad-suite-linux-x64-${OSS_TAG//-/}.tgz"
  tar -xzf tools/oss.tgz -C tools && rm tools/oss.tgz
fi
LIB=tools/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
[ -s "$LIB" ] || curl -fsSL -o "$LIB" \
  https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
tools/oss-cad-suite/bin/yosys -V
echo "ok: tools installed"
