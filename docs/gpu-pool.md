# GPU + FPGA pool (`--gpu`)

An NVIDIA GPU (built for a GTX 1660 / 1660 Ti / 1660 Super, sm_75, 6 GB) joins the boards as one more shard of the pool.

## What it does
- The GPU takes a consecutive slice of every trunk / lm_head matrix's device rows, **sized by `--gpu-weight W`** (speed vs one board, default 5 = roughly 192 GB/s / 36.4 GB/s; a 1660 Super is closer to 9).
- F32 / BF16 / Q4_K / Q6_K rows are computed straight from their GGUF encoding (uploaded once, lazily, on first use). Dequantisation is bit-identical to the host's (`test_gpu_pool`).
- It holds **no routed experts** (PTQ1_0 FWHT experts stay on the boards / host) and no MoE offload. Experts are dealt round-robin over the boards only.
- Plumbing: `shard_weights` / `expert_shards` in `PlanOptions`, `shard_row_split()` (the GPU and the boards use the same function, so slices always tile), `CudaBackend` in the `MultiAcceleratorBackend`.

## Use
```
cmake -DTRITFABRIC_CUDA=ON ...                       # needs the CUDA toolkit (nvcc); CMAKE_CUDA_ARCHITECTURES defaults to 75
fpga_pack_weights ... --out-dir DIR --cards 3 --gpu-weight 5    # card0..card2 images planned for 3 boards + the GPU
GPU=1 CARDS=3 GPU_WEIGHT=5 scripts/start_server.sh
```
The images must be packed with the same `--cards` / `--gpu-weight` you run with (the map hash differs otherwise and the session falls back to live packing).
The planner refuses to start if the GPU's slices exceed the VRAM budget (`--gpu-vram-mb`); lower `--gpu-weight` then.

## Limits - read before trusting it
- **Not bit-identical.** The GPU multiplies dequantised weights with f32 activations; the host quantises activations to Q8_K. Expect ~1e-3 relative differences on GPU rows, so greedy tokens can occasionally differ from the host-only / board-only run. Multi-board alone stays bit-identical; with `--gpu` it no longer is.
- **Never run on a GPU.** `src/cuda/cuda_backend.cu` was not even compiled here (no nvcc, no GPU in the build container). The math is tested through its CPU twin (`gpu_kernels.hpp`, `test_gpu_pool`); launch code, streams, tickets and memory handling are unverified. Expect first-compile fixes.
- Kernel v1 is simple (warp per row, per-element dequant); it is correct-by-construction but not tuned. First token is slow (lazy weight upload).
- Every matmul group adds one PCIe round trip to the GPU; with many small matrices this eats part of the gain.
- Prefill phase map stays off in pooled mode (as with multiple boards).

## Throughput estimate (model, not measurement)
The GPU only speeds up the trunk / lm_head share of the per-token weight stream; experts remain on boards/host. Trunk share of the 2.35 GB per token is **not known** (assumed ~45 %). Fixed host work ~15 ms.

| setup | tok/s (boards only) | with GPU (rough) |
|---|---|---|
| 1 board | ~22 | ~26-30 |
| 3 boards | 33-38 | ~36-42 |

Gain shrinks with more boards (trunk already well served) and with PCIe latency. Measure `trunk bytes / total bytes` first (`fpga_pack_weights` prints trunk MiB + expert slots).
