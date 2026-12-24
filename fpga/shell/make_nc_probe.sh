#!/usr/bin/env bash
# Writes nc_probe.qsf / .qpf: the shell of tf_shell.qsf with the probe of the new core instead of tf_matrix_core. Then, with Quartus Prime Pro 25.1:
#   quartus_syn nc_probe -c nc_probe && quartus_fit nc_probe -c nc_probe && quartus_sta nc_probe -c nc_probe && quartus_asm nc_probe -c nc_probe
# (first tf_shell_sys.qsys as for tf_shell: gen_qsys.ps1 / make_qsys.tcl; its core clock must match CORE_CLK_HZ). Result: output_files/nc_probe.sof
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
drop='core/(tf_matrix_core|ternary_ptq1_core|for32_bf16_unpacker|dsp_quant_core|fwht512_unit)\.sv'
awk -v drop="$drop" '
  $0 ~ drop { next }
  { print }
  /SYSTEMVERILOG_FILE .*core\/tf_act_loader.sv/ {
    n = split("nc_pkg nc_prims nc_grid_rom nc_dec nc_mvu_ch nc_mvu nc_probe_core", f, " ")
    for (i = 1; i <= n; i++) print "set_global_assignment -name SYSTEMVERILOG_FILE ../rtl/nc/" f[i] ".sv"
  }
  /VERILOG_MACRO "SYNTHESIS=1"/ { print "set_global_assignment -name VERILOG_MACRO \"NC_A10_DSP=1\""; print "set_global_assignment -name VERILOG_MACRO \"NC_PROBE_SHELL=1\"" }
' tf_shell.qsf > nc_probe.qsf
printf 'QUARTUS_VERSION = "25.1"\nPROJECT_REVISION = "nc_probe"\n' > nc_probe.qpf
[[ $(grep -c "rtl/nc/" nc_probe.qsf) == 7 && $(grep -c "tf_matrix_core.sv" nc_probe.qsf) == 0 ]] || { echo "tf_shell.qsf has changed: check this script"; exit 1; }
echo "written: nc_probe.qsf, nc_probe.qpf"
cat <<'T'
now, in fpga/shell, with Quartus Prime Pro 25.1:
  gen_qsys.ps1 (or qsys-script with make_qsys.tcl) if tf_shell_sys.qsys does not exist yet; its core clock must match CORE_CLK_HZ
  quartus_syn nc_probe -c nc_probe && quartus_fit nc_probe -c nc_probe && quartus_sta nc_probe -c nc_probe && quartus_asm nc_probe -c nc_probe
result: output_files/nc_probe.sof. Loading it into the board is up to you; this project never does that.
T
