#!/usr/bin/env bash
# Install the checker's tools: prebuilt binaries only, nothing compiled (about 2 minutes).
# They go to $RTLBENCH_TOOLS when it is set (the checker reads the same variable), else to ./tools.
set -euo pipefail
cd "$(dirname "$0")"
T=${RTLBENCH_TOOLS:-tools}
mkdir -p "$T/pdk"
OSS_TAG=${OSS_TAG:-2026-12-01}
if [ ! -x "$T/oss-cad-suite/bin/yosys" ]; then
  curl -fsSL -o "$T/oss.tgz" "https://github.com/YosysHQ/oss-cad-suite-build/releases/download/${OSS_TAG}/oss-cad-suite-linux-x64-${OSS_TAG//-/}.tgz"
  tar -xzf "$T/oss.tgz" -C "$T" && rm "$T/oss.tgz"
fi
LIB="$T/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib"
# a fixed commit of the library and its checksum, so timing numbers cannot drift with the upstream branch
[ -s "$LIB" ] || curl -fsSL -o "$LIB" \
  https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/b5dceb3c08fd30c9a1c5c0587bc6a57e0392080a/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
echo "ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9  $LIB" | sha256sum -c - > /dev/null \
  || { echo "the Sky130 library file does not match its checksum: $LIB"; exit 1; }
"$T/oss-cad-suite/bin/yosys" -V
echo "ok: tools installed in $T"
