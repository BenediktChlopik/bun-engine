#!/usr/bin/env bash
# Simulate the new core with Verilator (no Quartus, no board): fpga/sim/nc/run.sh [test ...]   tests: see the list below
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
OUT="${NC_SIM_DIR:-$PWD/../build-nc}"
build() {  # TOP TB [DIR]: one directory per test, so that a second run never takes the program of another test
  local D="${3:-$1}"
  verilator --cc --exe --build -j "$(nproc)" -O3 --x-assign fast --x-initial fast --noassert --unroll-count 4096 --unroll-stmts 100000 -Wno-fatal -Wno-lint -Wno-style \
    -CFLAGS "-O2 -march=native -ffp-contract=off -std=c++20 -I$PWD/sim/nc -I$PWD/../host/include" --Mdir "$OUT/$D" --top-module "$1" -f sim/nc/files.f "$PWD/sim/nc/$2" -o sim > "$OUT/$D.log" 2>&1 \
    || { grep -E "%Error|error:" "$OUT/$D.log" | head -20; exit 1; }
}
mkdir -p "$OUT"
[[ $# -gt 0 ]] || set -- probe mvu moe gdn gdnpre gdnpost gdnmem chain func xchg hc quant topk
for t in "$@"; do
  case $t in
    probe) build nc_probe_core tb_probe.cpp; "$OUT/nc_probe_core/sim" 175; "$OUT/nc_probe_core/sim" 200 ;;
    moe) build nc_moe tb_moe.cpp; "$OUT/nc_moe/sim" full; "$OUT/nc_moe/sim" share 4 ;;
    mvu) build nc_mvu tb_mvu.cpp; "$OUT/nc_mvu/sim" ;;
    gdn) build nc_gdn tb_gdn.cpp; "$OUT/nc_gdn/sim" 400 ;;
    gdnpre) build nc_gdn_pre tb_gdnpre.cpp; "$OUT/nc_gdn_pre/sim" 60 ;;
    gdnpost) build nc_gdn_post tb_gdnpost.cpp; "$OUT/nc_gdn_post/sim" ;;
    gdnmem) build nc_gdn_sys tb_gdnmem.cpp gdnmem; "$OUT/gdnmem/sim" 160 ;;
    chain) build nc_gdn_sys tb_chain.cpp chain; for n in 4 3 2; do "$OUT/chain/sim" $n; done ;;
    func) build nc_func tb_func.cpp; "$OUT/nc_func/sim" ;;
    xchg) build nc_xchg_sim tb_xchg.cpp; for n in 1 2 3 4; do "$OUT/nc_xchg_sim/sim" $n; done; "$OUT/nc_xchg_sim/sim" 4 dead; for g in "1 1" "3 2" "4 2"; do "$OUT/nc_xchg_sim/sim" $g; done ;;
    hc) build nc_hc tb_hc.cpp; "$OUT/nc_hc/sim" ;;
    quant) build nc_quant tb_quant.cpp; "$OUT/nc_quant/sim" ;;
    topk) build nc_topk_sim tb_topk.cpp; "$OUT/nc_topk_sim/sim" ;;
    *) echo "unknown test $t"; exit 2 ;;
  esac
done
