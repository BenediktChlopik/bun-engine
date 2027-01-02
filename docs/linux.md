# Linux port (R630 + FPGA 1768)

> **Priority: [3 bit first](decisions/0008-three-bit-first.md).** Read UD-IQ3 results first; ternary (AitherZeal) results are about the secondary path.

Status of the Linux port (plan of 2026-12-21, for a Dell PowerEdge R630). Everything below was built with
clang 18 on Ubuntu 24.04; nothing has run on the R630 or with a real card.

## Build

    bin/bun-engine fpga build       # all targets except oracle_dumper, test_gguf_and_pool and test_vision, which need Windows
    # optional: -DTRITFABRIC_ENABLE_THINLTO=ON, -DTRITFABRIC_PGO_GEN/USE=ON (same flags as the Windows build)

The source is TritFabric (`third_party/tritfabric`) with [`patches/tritfabric`](../patches/tritfabric).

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
| Hot weights (10.4 GiB) | mapped file | copied into 2 MB pages at the same addresses when enough RAM is free (`memory_hints.hpp`; `--no-huge-weights` turns it off). Measured on 2 cores of a cloud Xeon, CPU alone: 128.6 -> 125.7 ms per token |
| n-gram table (13 GB) | PrefetchVirtualMemory | read once with `pread` in the background. `madvise(MADV_WILLNEED)` on a large range loads only its start (measured: 4 of 64 MB), so the first Linux version hardly read it |
| n-gram rows of a token | page faults | all 16 rows are asked for first, then read. Rows that are not in RAM, measured on the test machine's disk: 1.36 -> 0.16 ms per token, 12 instead of 371 MB read for 200 tokens |
| FPGA transport | `Win32PcieTransport` (KMDF) | `LinuxVfioTransport` (`transport_vfio.cpp`): BAR0 mmap, DMA via `VFIO_IOMMU_MAP_DMA` |
| Scripts | `start_server.ps1` | `start_server.sh`, `setup_linux_fpga.sh`, `bun-engine-server.service` |

`compat_linux.hpp` (force-included) supplies `_aligned_malloc`, `_wfopen`, `gmtime_s`, and a /proc-based
`GetProcessMemoryInfo` for tests and benches.

## Verified here (no model, no card)

- `test_toolchain_smoke`, `test_qsa_kernels`, `test_weights_memory` pass.
- With a random-weight model of the real size: the engine gives the same tokens and bit-identical logits as before the changes to memory and disk reads; the server
  starts on a simulated board with the images of `bin/bun-engine fpga pack`.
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

## Multi-card and GPU pool

Implemented since the first port, still without a real board: `--fpga-cards N` (docs/multicard.md) and the optional
GPU shard `--gpu` (docs/gpu-pool.md). The measurement gate on one real card is open ([#62](https://github.com/BenediktChlopik/bun-engine/issues/62)), so the default
split for N cards and the GPU weight are model estimates. Step-by-step install for agents: [README, Installation](install.md).

## HDL simulation

Installed: Icarus Verilog 12, Verilator 5.020, GHDL 4.1. The project's regression (`third_party/tritfabric/fpga/sim/run_sim.ps1`) is written for
Questa and needs Intel's encrypted `twentynm_mac` model, so it does not run on these. Instead of that model Verilator can take
`fpga/sim/twentynm_mac_stub.sv` (patch `tritfabric/09`, a behavioural stand-in, not the atom); with Verilator 5.020 the DSP test passes with it
(1,066,308 compared, 0 mismatches), in `third_party/tritfabric/fpga`:

```bash
verilator --binary --timing -Wno-fatal --top-module tb_dsp_sumof2 rtl/core/tf_prims.sv sim/twentynm_mac_stub.sv sim/tb_dsp_sumof2.sv && obj_dir/Vtb_dsp_sumof2
```

The whole matrix core and `tb_fp32_units` still do not build: 5.020 does not support delayed assignment to an array inside a for loop
(`tf_act_loader.sv`, `fp32_assist_unit.sv:752`). Icarus rejects the SystemVerilog used (break, packages). Next step: [#62](https://github.com/BenediktChlopik/bun-engine/issues/62).
