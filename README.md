# TritFabric (Linux)

Inference engine for **`AitherZeal-35B-v2-PTQ1_0-MoTE`** (Qwen4-35B-A3B, ternary MoE) on **CPU + Microsoft FPGA 1768**
(Arria 10), optionally with an **NVIDIA GPU**. This repository is the Linux port of
[flufy3d/TritFabric](https://github.com/flufy3d/TritFabric): C++20 / clang / AVX2 / Xbyak host engine, OpenAI-compatible
server, FPGA runtime over VFIO, multi-card pool, GPU shard.

> **Install (humans and AI agents): [`INSTALLATION.md`](INSTALLATION.md).** Linux only. The original Windows README is kept
> in [`docs/README-upstream-windows.md`](docs/README-upstream-windows.md).

## What works, and what has been verified

| Part | State |
|---|---|
| Host engine, bit-exact to the llama.cpp oracle (rel L2 = 0) | Upstream, measured on Windows. Linux build compiles, unit tests pass here. |
| Linux port (`compat_linux`, POSIX platform layer, `ms_abi` JIT calls) | Builds; host tests pass. **The model itself was never run in this port.** |
| FPGA over VFIO (`LinuxVfioTransport`) | Written against the mock transport. **Never run on a real board.** |
| Multi-card (N boards, row and expert sharding, bit-identical sums) | Tested with mocks (`test_multicard`). Not on hardware. |
| **Bantam on the GPU + experts on the FPGAs** | Full generation matches the tritfabric engine on a random-weight model (CPU build, mock board). **Never run on a real GPU or board.** |
| Old: own GPU shard and GPU-only mode (CUDA, auto-balance) | Written, host side tested. **`cuda_backend.cu` was never compiled (no nvcc here) and never run on a GPU.** |
| IQ3_XXS and 256K context | IQ3_XXS dequant verified against ggml tables; no such model exists. 256K: state sizing tested (`test_ctx256k`), not end to end. |
| Docker image | Written, not built. |

Speeds below are **upstream's** numbers (Windows, i7-5820K, one board, no GPU). Estimates for other setups are models, not
measurements: [`docs/multicard.md`](docs/multicard.md), [`docs/gpu-pool.md`](docs/gpu-pool.md).

| Setup | tok/s | Source |
|---|---:|---|
| Host-only, 64K context | 15.3 | upstream, measured |
| Host + 1 FPGA, 64K | 20.9 (30.4 with n-gram speculation) | upstream, measured |
| 128K context | 20.4 | upstream, measured |
| R630 (128 GB DDR4) with 1 / 2 / 3 boards | ~22 / 26-30 / 33-38 | estimate |
| Host + GPU only (GTX 1660) | not estimated | needs a measurement |

## Updates (this port, newest first)

- **UD-IQ3_XXS on the boards:** `scripts/bantam.sh run --quant UD-IQ3_XXS` sends 3-bit experts to the FPGAs' Q4_K engine (3 boards: up to 31 of 40 layers); works with llama.cpp RPC too. Simulated only.
- **Bantam integration:** [Bantam](https://github.com/BenediktChlopik/bantam) computes everything but the experts on the GPU, the FPGAs compute the experts. Unmodified submodule + external ggml backend, no patches ([docs/bantam.md](docs/bantam.md)).
- **Docker:** `Dockerfile`, host-only / CUDA / FPGA run commands (INSTALLATION.md section 11).
- **GPU-only auto-balance:** `--gpu-share auto` measures host and GPU at start-up and balances the row split; small matrices stay on the host.
- **GPU-only mode:** `--gpu` without `--fpga`, `BACKEND=gpu`: test the GPU first, add boards later.
- **INSTALLATION.md:** Linux install guide for AI agents.
- **GPU shard + IQ3_XXS + 256K context** (GPU never run, see table above).
- **Multi-card:** N boards with sharded rows and experts.
- **Linux port:** VFIO transport, build scripts, `start_server.sh`.

## Quick start

```bash
git clone https://github.com/BenediktChlopik/tritfabric-linux && cd tritfabric-linux
cmake -S host -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
ninja -C build-linux tritfabric_server
# model (21.9 GiB) from https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE -> models/qwen4-ternary/
scripts/start_server.sh fg
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"aitherzeal-35b","messages":[{"role":"user","content":"Hello!"}]}'
```
clang is required (the bit-exact kernels need `-ffp-contract=fast-honor-pragmas`); a Haswell-or-newer CPU (AVX2/FMA) and
32 GB RAM; keep the model on an SSD.

Choose the backend with `scripts/start_server.sh` environment variables:

| Command | Runs on |
|---|---|
| `scripts/bantam.sh run` | **GPU (Bantam) + experts on the boards** (`CARDS=0`: experts on the CPU); see [docs/bantam.md](docs/bantam.md) |
| `scripts/start_server.sh fg` | auto: boards if bound to `vfio-pci`, else host only |
| `BACKEND=host ...` | CPU only |
| `BACKEND=gpu ...` | CPU + NVIDIA GPU, no boards (build with `-DTRITFABRIC_CUDA=ON`); host/GPU row split is auto-balanced at start-up |
| `CARDS=3 ...` | CPU + 3 FPGA boards |
| `GPU=1 CARDS=3 GPU_WEIGHT=5 ...` | CPU + 3 boards + GPU (experts only on the boards) |
| Docker | [`INSTALLATION.md` section 11](INSTALLATION.md) |

The server is OpenAI-compatible (`/v1`, streaming, tool calls, reasoning efforts `off|low|high|xhigh`, prefix cache,
image input). Reference: [`docs/server.md`](docs/server.md).

## How it works

- **Host** keeps state and control: Q8 KV, f32 GDN state, QSA indexer + exact top-k, cold experts, its share of every
  trunk matrix. Xbyak kernels reproduce llama.cpp's arithmetic bit for bit.
- **FPGA boards** hold hot routed experts (PTQ1_0) and a row share of every trunk matrix in their own DDR4; per token only
  activations and partial sums cross PCIe. With N boards the rows and experts are sharded and the host sums in router
  order, so results stay bit-identical.
- **GPU** (optional) is one more weighted shard of the trunk rows, or the only accelerator in GPU-only mode. Not
  bit-identical (about 1e-3 relative). Routed experts have no GPU kernel and stay on the boards or the host.
- **Model:** 40 layers (30 Gated-DeltaNet, 10 QSA sparse attention), 256 experts (8 active), 2.35 GB of active weights per
  token. Quality is below the 4-bit base model (code and broad knowledge most): [`reports/quality-benchmarks.md`](reports/quality-benchmarks.md).

## Documentation

| | |
|---|---|
| [`INSTALLATION.md`](INSTALLATION.md) | Full Linux install for AI agents: build, model, FPGA/VFIO, GPU, systemd, Docker, troubleshooting |
| [`docs/linux.md`](docs/linux.md) | Linux port details: VFIO transport, setup scripts |
| [`docs/multicard.md`](docs/multicard.md) | Multi-board operation and tok/s estimates |
| [`docs/bantam.md`](docs/bantam.md) | GPU through Bantam, experts on the FPGAs |
| [`docs/gpu-pool.md`](docs/gpu-pool.md) | GPU shard, GPU-only mode, auto-balance, IQ3_XXS, 256K |
| [`docs/server.md`](docs/server.md), [`docs/faq.md`](docs/faq.md), [`docs/architecture.md`](docs/architecture.md) | Server API, FAQ, dataflow (upstream) |
| [`AGENTS.md`](AGENTS.md) | Rules for agents working in this repo (the GPU path is an opt-in exception to "no GPU dependency") |

## Layout

`host/` engine, server, FPGA runtime, CUDA backend, tests · `fpga/` RTL and Quartus project · `scripts/` start, setup and
verify scripts · `docs/` · `reports/` upstream measurements · `Dockerfile`. `models/` and `runs/` are git-ignored.

## Credits and license

[flufy3d/TritFabric](https://github.com/flufy3d/TritFabric) (engine, RTL, measurements), Qwen team (base model, Apache-2.0),
[Aitherium](https://github.com/Aitherium/aitherkvcache) (ternary quantization), llama.cpp (numerical oracle, IQ3_XXS
tables, MIT), Xbyak. Original TritFabric code and docs are MIT ([`LICENSE`](LICENSE)); third-party licenses stay with their
projects ([`third_party/README.md`](third_party/README.md)).
