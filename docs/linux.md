# Linux port (R630 + FPGA 1768)

Status of the plan "TritFabric under Linux on a Dell PowerEdge R630" (2026-12-21). Everything below was built with
clang 18 on Ubuntu 24.04; nothing has run on the R630 or with a real card.

## Build

    cmake -S host -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
    ninja -C build-linux            # all targets except the oracle dumper
    # optional: -DTRITFABRIC_ENABLE_THINLTO=ON, -DTRITFABRIC_PGO_GEN/USE=ON (same flags as the Windows build)

clang is required: the oracle-parity kernels rely on `#pragma clang fp contract(off)`. The Linux build uses the same
`-ffp-contract=fast-honor-pragmas` policy as the clang-cl build, so numerics match Windows by construction.
Windows code paths are kept (`#ifdef _WIN32`), so upstream stays buildable on both.

## What changed

| Area | Windows | Linux |
|---|---|---|
| GGUF mapping | CreateFileMapping | `mmap` (`gguf_loader.cpp`) |
| Workspace | VirtualAlloc + large pages | anonymous `mmap`, `MAP_HUGETLB` then THP hint |
| Thread pool | WaitOnAddress, group affinity | futex on the low 32 bits of the control word, `pthread_setaffinity_np`, cores from sysfs `thread_siblings_list` |
| JIT kernels | Win64 ABI | **unchanged machine code**; called through `__attribute__((ms_abi))` function types (`jit_abi.hpp`) |
| Timers | QueryPerformanceCounter | `CLOCK_MONOTONIC` (1 ns ticks), TSC calibrated against `CLOCK_MONOTONIC_RAW` |
| File I/O (images, snapshots) | ReadFile / WriteFile | `pread` / `write`, `rename` |
| HTTP server | Winsock | POSIX sockets, `MSG_NOSIGNAL`, SIGINT/SIGTERM stop |
| Hot-weight pinning | VirtualLock | `mlock` (needs `LimitMEMLOCK`) |
| FPGA transport | `Win32PcieTransport` (KMDF) | `LinuxVfioTransport` (`transport_vfio.cpp`): BAR0 mmap, DMA via `VFIO_IOMMU_MAP_DMA` |
| Scripts | `start_server.ps1` | `start_server.sh`, `setup_linux_fpga.sh`, `tritfabric-server.service` |

`compat_linux.hpp` (force-included) supplies `_aligned_malloc`, `_wfopen`, `gmtime_s`, and a /proc-based
`GetProcessMemoryInfo` for tests and benches.

## Verified here (no model, no card)

- `test_toolchain_smoke`, `test_qsa_kernels` pass.
- `test_trunk_xbyak`: every model-free parity block passes (0 mismatches, rel L2 = 0); the run stops at the first
  block that opens the GGUF.
- `fpga_gate_g4_verify --mock --skip-golden` PASSED; `test_fpga1768_backend --skip-engine --skip-golden` PASSED.
- The HTTP layer answers curl and `stop()` returns immediately.

## Not verified (needs hardware or files that are not here)

- Layer-oracle tests, greedy-token equality against the Windows runs, any tok/s number: need the 23.5 GB GGUF and the
  oracle dumps. Run `ctest` in `build-linux` once `models/` and `runs/oracle` exist.
- `LinuxVfioTransport` was written against the vfio uAPI without a device. The BAR0 contract check in `open()` and
  Gate G4 `--live` are the first real tests. Setup: `sudo scripts/setup_linux_fpga.sh`, kernel `intel_iommu=on`.
- `test_gguf_and_pool` and `test_vision` still use Win32 calls and are not ported.
- `test_ptq1_xbyak` stops at the first GGUF open (model missing), earlier blocks pass.

## Multi-card (plan phases 6 to 11): not started, on purpose

Phase 6 is a measurement gate on one real card (is the card really only half busy, and does moving rows to it help?).
Phases 7 to 11 change `RowSplit`, the packer, the DDR4 images and MoE residency, and their value depends on that
measurement. Doing them without a card would be refactoring blind. `LinuxVfioOptions::index` and
`find_fpga_bdfs()` already exist so that N transports can be opened once the abstraction is added.

## HDL simulation

Installed: Icarus Verilog 12, Verilator 5.020, GHDL 4.1. The project's regression (`fpga/sim/run_sim.ps1`) is written for
Questa and needs Intel's encrypted `twentynm_mac` model, so it does not run on these. Verilator lints the whole matrix
core; its only error is the missing `twentynm_mac` (tf_prims.sv:182). Verilator cannot build `tb_fp32_units`
(delayed assignment to an array inside a for loop, `fp32_assist_unit.sv:752`), and Icarus rejects the SystemVerilog
used (break, packages). A behavioral `twentynm_mac` stub would be the next step to simulate the core with Verilator.
