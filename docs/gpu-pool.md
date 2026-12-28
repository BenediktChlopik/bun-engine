# GPU + FPGA pool (`--gpu`)

> **Secondary path.** This page is about the ternary AitherZeal engine or its hardware. The priority is [3-bit models](decisions/0008-three-bit-first.md); nothing here loads a 3-bit file.

> **For GPU use, prefer [llama.cpp + FPGA experts](bun-engine.md).** The CUDA backend described here compiles (nvcc 13.0, for the GTX 16 and RTX 20) but has never run on a card.

An NVIDIA GPU (built for a GTX 1660 / 1660 Ti / 1660 Super, sm_75, 6 GB) joins the boards as one more shard of the pool.

## What it does
- The GPU takes a consecutive slice of every trunk / lm_head matrix's device rows, **sized by `--gpu-weight W`** (speed vs one board, default 5 = roughly 192 GB/s / 36.4 GB/s; a 1660 Super is closer to 9).
- F32 / BF16 / Q4_K / Q6_K rows are computed straight from their GGUF encoding (uploaded once, lazily, on first use). Dequantisation is bit-identical to the host's (`test_gpu_pool`).
- It holds **no routed experts** (PTQ1_0 FWHT experts stay on the boards / host) and no MoE offload. Experts are dealt round-robin over the boards only.
- Plumbing: `shard_weights` / `expert_shards` in `PlanOptions`, `shard_row_split()` (the GPU and the boards use the same function, so slices always tile), `CudaBackend` in the `MultiAcceleratorBackend`.

## Use
```
cmake -DBUN_ENGINE_CUDA=ON ...                       # needs the CUDA toolkit (nvcc); CMAKE_CUDA_ARCHITECTURES defaults to 75
fpga_pack_weights ... --out-dir DIR --cards 3 --gpu-weight 5    # card0..card2 images planned for 3 boards + the GPU
GPU=1 CARDS=3 GPU_WEIGHT=5 scripts/start_server.sh
```
The images must be packed with the same `--cards` / `--gpu-weight` you run with (the map hash differs otherwise and the session falls back to live packing).
The planner refuses to start if the GPU's slices exceed the VRAM budget (`--gpu-vram-mb`); lower `--gpu-weight` then.

## Limits - read before trusting it
- **Not bit-identical.** The GPU multiplies dequantised weights with f32 activations; the host quantises activations to Q8_K. Expect ~1e-3 relative differences on GPU rows, so greedy tokens can occasionally differ from the host-only / board-only run. Multi-board alone stays bit-identical; with `--gpu` it no longer is.
- **Never run on a GPU.** `src/cuda/cuda_backend.cu` was first compiled and linked on 27 December 2026 (nvcc 13.0.88, sm_75); that took three fixes: a clang flag went to nvcc, two includes had a wrong folder, and the file needs C++20. The math is tested through its CPU twin (`gpu_kernels.hpp`, `test_gpu_pool`); launch code, streams, tickets and memory handling are unverified.
- Kernel v1 is simple (warp per row, per-element dequant); it is correct-by-construction but not tuned. First token is slow (lazy weight upload).
- Every matmul group adds one PCIe round trip to the GPU; with many small matrices this eats part of the gain.
- Prefill phase map stays off in pooled mode (as with multiple boards).

## Throughput estimate (model, not measurement)
The GPU only speeds up the trunk / lm_head share of the per-token weight stream; experts remain on boards/host. Trunk share of the 2.35 GB per token is **not known** (assumed ~45 %). Fixed host work ~15 ms.

| setup | tok/s (boards only) | with GPU (rough) |
|---|---|---|
| 1 board | 21 | ~26-30 |
| 3 boards | ~27 | not known: the old number counted every board at full memory speed ([why](multicard.md#speed-estimate)) |

Gain shrinks with more boards (trunk already well served) and with PCIe latency. Measure `trunk bytes / total bytes` first (`fpga_pack_weights` prints trunk MiB + expert slots).

## Bantam (llama.cpp patch set) - what carried over, what did not
- **Experts only on the boards, everything else to the GPU:** done. `default_split_for_gpu_pool` leaves the host 3-5 % of the big streaming classes (trunk, hc, lm_head, BF16) and the GPU's `--gpu-weight` decides its share of the device rows. Router / hc_up stay at the frozen 0.5 (tiny, latency bound). Misses of the boards' expert residency are still computed by the host (nobody else can).
- **IQ3_XXS (3.06 bpw):** the GPU kernel dequantises it bit-identically to ggml's `dequantize_row_iq3_xxs` (tables copied from llama.cpp @ 7a7142b, MIT; `test_gpu_pool`). IQ3_XXS matrices are GPU-only (no host kernel, no FPGA format): the GPU shard owns all their rows. **No IQ3_XXS version of AitherZeal exists and I cannot make one** (needs the source weights + llama.cpp's quantizer); the ternary experts (PTQ1_0, 1.75 bpw) are already below 3 bit anyway. So this is groundwork, not something you can run today.
- **256K context:** `StateCache(262144)` constructs (KV ~2.7 GiB + indexer ~0.4 GiB in Q8_0 on the host; `test_ctx256k`). The engine's decode/prefill path was audited to 128K (`reports/m6-128k-and-hardening.md`), **256K is not run end-to-end**. Use `--ctx 262144`.
- **QSA gather attention (patch 04):** already how bun-engine works (`qsa_sparse_fa.cpp` reads only the Top-K selected rows) - nothing to port.
- **VRAM expert cache + prefetch (patches 01/03):** not applicable with experts on the boards only; would need a CUDA PTQ1_0 expert kernel (+ FWHT-512, Q8_0) - possible later if you want hot experts on the GPU too.
- **Pinned host memory:** the GPU backend already stages activations/outputs in pinned memory.

## GPU first, boards later (GPU-only mode)
`--gpu` without `--fpga` runs host + GPU only (all experts on the host):

```
cmake -S host -B build-linux -DBUN_ENGINE_CUDA=ON && ninja -C build-linux
BACKEND=gpu scripts/start_server.sh fg                 # or: build-linux/bun-engine --gpu ... (share: auto)
```
No FPGA image, hotness file or vfio setup is needed. Later add the boards: pack images with `--cards N --gpu-weight W`, then `GPU=1 CARDS=N scripts/start_server.sh` (`BACKEND=auto`).

**Making the engines about equally fast** (nobody should wait for the other):
- GPU-only, automatic (default, `--gpu-share auto`): at start-up the engine times the real kernels on a synthetic 75 MiB Q4_K matrix, the host on the engine's decode threads and the GPU through its real submit path, plus the fixed cost of one GPU call (a 64-row matrix). It then solves "host time = GPU time": the GPU takes `rg / (rg + rh)` of a large matrix, scaled by `1 - L*rh/M` for a matrix of M rows (L = call latency, rh/rg = rows per second), and matrices where that falls below 5 % stay entirely on the host. The line `[gpu] balance: host ... GPU ... -> share ...` shows what it measured. `src/balance.cpp`, `tests/test_balance.cpp` (the solver and the split are tested; the CUDA probe `probe_gpu_rates` needs a GPU and has never run).
- GPU-only, fixed: `--gpu-share 0.8` (what auto gives for a GPU 4x faster than the host). Only for comparing.
- Limit: the routed experts (PTQ1_0) have no GPU kernel and stay on the host, and they depend on the attention output, so they run while the GPU idles. Balancing makes both finish together *inside each matmul*; it cannot overlap the expert phase. The host also measures with its caches warm, so real decode can be a little slower than the measured rate.
- With boards: `--gpu-weight` (default 5 = GPU bandwidth / one board's 36.4 GB/s; a 1660 Super is nearer 9).
- Check the result with the line the GPU prints at shutdown: `[gpu] ...: N submits, host blocked X ms over M waits`. Blocked time that is a large part of the run = the GPU side is the slow one: lower `--gpu-share` / `--gpu-weight`. Near zero = the GPU finishes first: raise it. These are starting values from a bandwidth model, not measurements.
- 6 GB VRAM caps the GPU's share (the planner aborts when the slices do not fit, `--gpu-vram-mb`).
