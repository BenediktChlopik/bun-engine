#!/usr/bin/env bash
# Simulate the new core with Verilator (no Quartus, no board): fpga/sim/nc/run.sh [test ...]   tests: probe gdn ...
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
OUT="${NC_SIM_DIR:-$PWD/../build-nc}"
build() {  # TOP TB
  verilator --cc --exe --build -j "$(nproc)" -O3 --x-assign fast --x-initial fast --noassert --unroll-count 4096 --unroll-stmts 100000 -Wno-fatal -Wno-lint -Wno-style \
    -CFLAGS "-O2 -march=native -ffp-contract=off -std=c++20 -I$PWD/sim/nc" --Mdir "$OUT/$1" --top-module "$1" -f sim/nc/files.f "$PWD/sim/nc/$2" -o sim > "$OUT/$1.log" 2>&1 \
    || { grep -E "%Error|error:" "$OUT/$1.log" | head -20; exit 1; }
}
mkdir -p "$OUT"
[[ $# -gt 0 ]] || set -- probe gdn
for t in "$@"; do
  case $t in
    probe) build nc_probe_core tb_probe.cpp; "$OUT/nc_probe_core/sim" 175; "$OUT/nc_probe_core/sim" 200 short ;;
    gdn) build nc_gdn tb_gdn.cpp; "$OUT/nc_gdn/sim" 400 ;;
    *) echo "unknown test $t"; exit 2 ;;
  esac
done
