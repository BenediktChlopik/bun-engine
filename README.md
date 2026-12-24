# TritFabric Linux: a 35B model on small GPUs and $50 FPGAs

Runs Qwen4-35B-A3B on a used RTX 2060 or GTX 1660, on both together, or with old Microsoft FPGA 1768 boards.

## Speed estimates (tok/s)

> **Estimates, not measurements**, except the value in bold. This fork has so far run only in simulation: no real GPU, FPGA or model file.

**UD-IQ3_XXS** (3-bit, 16K context)

| GPU | No FPGA | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---:|---:|---:|---:|
| RTX 2060 + GTX 1660, newer engine, `--mtp` | 40-54 | 44-57 † | 44-57 † | 44-57 † |
| RTX 2060 + GTX 1660, `--mtp` | 37-46 | 38-47 | 38-47 | 38-47 |
| RTX 2060 + GTX 1660 | 34-36 | 33-37 | 33-37 | 33-37 |
| GTX 1660 SUPER | **27-30 (measured)** | 24-27 | 27-30 | 28-32 |
| RTX 2060 | 27-30 | 24-27 | 27-30 | 28-32 |
| GTX 1660 | 24-26 | 22-24 | 24-27 | 25-28 |

**AitherZeal** (ternary, weaker answers, made for the FPGAs)

| GPU | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---:|---:|---:|
| RTX 2060 / GTX 1660 SUPER | 28-32 | 29-33 | 30-34 |
| GTX 1660 | 25-28 | 25-28 | 26-29 |
| None (Dell R630, rougher estimate) | 22 | 26-30 | 33-38 |

- **Two GPUs + FPGA:** the boards compute what the GPU's expert cache misses, instead of waiting for an upload. More boards do not help
  more. With Bantam's engine that is about a draw with no FPGA; a gain needs the newer engine.
- **†** `ENGINE=fast` with boards uses our small patch ([patches/fast-engine](patches/fast-engine)). The patch compiles, but **its board path
  has never run**: it needs CUDA.
- Both two-GPU setups need ~18 GiB of RAM. With less, the boards hold fixed layers instead: ~30-32 with one board.
- **One GPU + one FPGA** is probably slower than the GPU alone with UD-IQ3_XXS (rows 4-6 were estimated for boards holding fixed layers).
- A GPU plus 3 boards needs 4 PCIe slots.
- Take the upper ends with caution, above all 40-54: the newer engine's gain was measured only on much newer cards (+3 to +26 %).
  **`scripts/bantam.sh tune` measures what your machine really does.**

<details>
<summary>Measured by the original authors, and how we estimate</summary>

| Measured | Model | Context | tok/s |
|---|---|---:|---:|
| i7-5820K, CPU only | AitherZeal | 64K | 15.3 |
| + 1 FPGA | AitherZeal | 64K | 20.9 |
| + 1 FPGA, n-gram speculation | AitherZeal | 64K | 30.4 |
| + 1 FPGA | AitherZeal | 128K | 20.4 |
| GTX 1660 SUPER, Bantam | UD-IQ3_XXS | 16K | 27-30 |

Sources: [TritFabric reports](reports/),
[Bantam lab notebook](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md). `python3 scripts/estimate_tps.py` prints
the calculation. Main assumptions:

- **GPU:** Bantam's profile of a 1660 SUPER, ~20 ms per token. The RTX 2060 counts as equal, the GTX 1660 as 4.7 ms slower.
- **Boards:** cycle counts measured on a real board, plus 4-8 ms per token for handoffs (assumed).
- **Two GPUs:** 92-96 % of the experts come from the shared cache. Bantam measured 73 % with 11 % of the experts cached and 87 % with
  22 %; two cards hold ~56 %.
- **`--mtp`:** 74 % (prose) to 93 % (code) of the guesses are right, as Bantam measured. On one card with a small cache that gave only
  +4 to +15 %.
- **Newer engine:** saves 2-4 ms per token (assumed).
- **Boards on cache misses:** they take 80 % of the misses; each layer with a miss costs 0.1-0.2 ms extra, inside the graph 0.03-0.08 ms
  (both assumed).

</details>

## Start

Needs Linux, an NVIDIA GPU (RTX 20 / GTX 16 or newer), the CUDA 12 toolkit, clang, cmake and ninja.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/tritfabric-linux && cd tritfabric-linux
scripts/gpu_driver.sh                    # checks card, driver and toolkit
scripts/bantam.sh build                  # engine 1 (Bantam)
scripts/bantam.sh build-fast             # engine 2 (newer llama.cpp)
scripts/bantam.sh download UD-IQ3_XXS    # ~28 GB

CARDS=0 scripts/bantam.sh tune           # tries the settings, keeps the fastest (CARDS = number of FPGAs)
runs/bantam/start-tuned.sh               # starts that one
```

`tune` tries both engines, where the experts live, the draft head (`--mtp`), how much the CPU takes over, the CPU socket and the prompt
block size. Every try loads the model again, so it takes a while. For one of two GPUs: `CUDA_VISIBLE_DEVICES=0`.

By hand instead:

```bash
CARDS=0 scripts/bantam.sh run --quant UD-IQ3_XXS               # one GPU
CARDS=0 ENGINE=fast scripts/bantam.sh run --quant UD-IQ3_XXS   # one GPU, newer engine
CARDS=3 scripts/bantam.sh run --quant UD-IQ3_XXS               # one GPU + 3 FPGAs
CARDS=0 scripts/bantam.sh cluster --mtp                        # two GPUs
CARDS=1 scripts/bantam.sh cluster --mtp                        # two GPUs + 1 FPGA
scripts/bantam.sh bench                                        # tok/s of the running server; please send us yours
```

The server speaks the OpenAI API on `http://127.0.0.1:8080/v1`. FPGA setup, AitherZeal, Docker and systemd:
[INSTALLATION.md](INSTALLATION.md), written so that an AI agent can follow it.

**A laptop as a third GPU** (e.g. Legion 5 with RTX 2060): `scripts/bantam.sh worker <its address>` there, `--rpc <address>:50052` here
([steps](INSTALLATION.md#a-laptop-with-a-gpu-as-second-machine-eg-lenovo-legion-5-rtx-2060-6-gb)). It can also make things slower, so let
`tune --rpc ...` compare. The link has no login and no encryption: trusted LAN only.

## How it works

The model has 10,240 small "expert" networks and uses 8 per layer for each token. The GPU computes everything else. The experts are cached
on the GPUs, with the rest in RAM, or sit in the FPGAs' own memory.

What this fork adds to [TritFabric](https://github.com/flufy3d/TritFabric):

- **GPU support** through [Bantam](https://github.com/BenediktChlopik/bantam), an unpatched submodule, so updates merge cleanly.
- **3-bit models on the FPGAs** without a new bitstream (IQ3_XXS weights change by ~1.9 %).
- **Several boards and several GPUs** for one model, with automatic planning.
- **Linux** instead of Windows, using the kernel's VFIO.

## Tests

With random-weight models of the real shape, simulated boards and CPU processes in place of the GPUs, compared with plain llama.cpp or the
original engine:

| Setup | Same tokens |
|---|---|
| AitherZeal, experts on the CPU | 12 of 12 |
| UD-IQ3 on simulated boards | 9 to 11 of 12, the rest near ties |
| Two GPUs + 1 board | 16 of 16 |
| Two GPUs, shared cache, `--mtp`, both engines | 16 of 16 |
| Two GPUs + 1 board, `--mtp` | 16 of 16 |
| Board computes the cache misses, newer engine | 16 of 16 |
| Board computes the cache misses, Bantam's engine | 10, then a near tie |
| Fixed layers + cache on the main GPU, with and without `--mtp` | 16 of 16 |
| `tune` against a stand-in server | picks the fastest settings |

Not tested: CUDA, real boards, accepted `--mtp` guesses, a real network.

## More

[GPU + FPGA in detail](docs/bantam.md) · [several boards](docs/multicard.md) · [Linux port](docs/linux.md) · [own server](docs/server.md) ·
[FAQ](docs/faq.md) · [architecture](docs/architecture.md) · [answer quality](reports/quality-benchmarks.md) ·
[original README](docs/README-upstream-windows.md)

**Credits:** [flufy3d/TritFabric](https://github.com/flufy3d/TritFabric) (engine, FPGA design),
[mohamed-rabee3/bantam](https://github.com/mohamed-rabee3/bantam) (35B on a 6 GB card), the Qwen team,
[Aitherium](https://github.com/Aitherium/aitherkvcache), Unsloth, llama.cpp, Xbyak. MIT ([LICENSE](LICENSE)); third-party parts keep
[their own licenses](third_party/README.md).
