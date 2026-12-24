# TritFabric Linux: a 35B model on small GPUs and $50 FPGAs

Runs Qwen4-35B-A3B on a used RTX 2060 or GTX 1660, on both together, or with old Microsoft FPGA 1768 boards.

## Speed estimates with a 256K window (tok/s)

> **Estimates, not measurements.** This fork has so far run only in simulation: no real GPU, FPGA or model file.
> First number pair: a fresh chat. Second: the window is nearly full.

**UD-IQ3_XXS** (3-bit)

| GPU | No FPGA | With FPGA |
|---|---:|---:|
| **RTX 2060 + GTX 1660, newer engine, `--mtp`** | **37-47** / 30-38 | 45-57 / 35-45 † |
| RTX 2060 + GTX 1660, newer engine | 35-39 / 28-31 | - |
| RTX 2060 + GTX 1660, Bantam's engine, `--mtp` | 35-41 / 29-34 | 39-46 / 31-38 |
| RTX 2060 or GTX 1660 SUPER | 24-25 / 20-21 | 1: 24-27 / 20-23, 3: 28-32 / 23-26 |
| GTX 1660 | 21-22 / 18-19 | 1: 22-24 / 19-21, 3: 25-28 / 21-24 |

**AitherZeal** (ternary, weaker answers, made for the FPGAs)

| GPU | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---:|---:|---:|
| RTX 2060 / GTX 1660 SUPER | 28-32 / 23-26 | 29-33 / 24-27 | 30-34 / 24-28 |
| GTX 1660 | 25-28 / 21-24 | 25-28 / 21-24 | 26-29 / 22-24 |
| None (Dell R630, rougher, full window) | 21 | 25-29 | 32-37 |

**How to get 40 tok/s or more**

1. Two GPUs, the newer engine and ~18 GiB of free RAM.
2. Let the CPU compute most of the cache misses. On a GTX 1660 SUPER others measured 42 instead of 29 tok/s from that alone (short chat).
   It depends on CPU and RAM, so `tune` tries it.
3. A draft model: `--mtp`, or `--dflash` (DFlash2, strongest on code). `tune` tries both.
4. Behind a nearly full window 40 is **not** expected without boards. Ways up: `QUANT_NAME=UD-IQ2_XXS` (faster, weaker answers) or a third
   GPU.

- **†** The boards need our patch in the newer engine; that path has never run. One to three boards are estimated the same there.
- **Reading a long prompt takes a while:** 213K tokens took about 14 minutes on a 6 GB card (Bantam). Later turns reuse it.
- **KV cache:** `q4_0` above 64K. 256K is about the limit of a 6 GB card with the KV on the GPU.
- **PCIe slots:** a GPU plus 3 boards needs 4, two GPUs plus 4 boards need 6.

## What the FPGAs are good for

**They do not make a single chat much faster.** The boards compute only the experts, about 5-9 ms of a 30-37 ms token, and take turns with
the GPU in every layer. Even with experts in no time, an RTX 2060 would stop at 36-42 tok/s. With two GPUs, more than one board adds nothing.

**Better: let them work on their own.** `dual` starts two independent servers, one on the GPUs and one on the boards. Use the GPUs for your
chat and the boards for a second request, such as a background agent.

| Estimate, 16K, no `--mtp` | GPU server (UD-IQ3_XXS) | Board server (AitherZeal) | Both together, at most |
|---|---:|---:|---:|
| RTX 2060 + GTX 1660, 1 board | 37-43 | 20-21 (measured without a GPU) | 57-64 |
| 2 boards | 37-43 | 26-30 | 63-73 |
| 3 boards | 37-43 | 33-38 | 70-81 |

- The sum counts two requests at the same time, not one chat. There is no estimate for 4 boards.
- Both servers share the CPU and RAM. How much that costs is unknown, so the sums are upper limits; `bench --with` measures it.
- AitherZeal gives weaker answers than UD-IQ3_XXS ([comparison](docs/faq.md#is-this-a-1-bit-model-how-good-is-it)).
- About 43 GiB of RAM keeps everything in memory.

**Much faster without the FPGAs** (reports by others, not checked by us):

- **[Strata](https://github.com/niko1221/strata/issues/9394)**, another engine: one report has 54 tok/s on an RTX 3060 Laptop (6 GB), 75-89 with
  DFlash2 and system tuning, against 32 with a llama.cpp that had no expert cache. Our FPGA plugin does not work with it.
- **A used RTX 3090:** [155-314 tok/s](https://github.com/feveromo/qwen4-3090) depending on engine and text; asking price around 925 EUR in
  December 2026.

Full research (German): [report and notes](<research_notes/Mehr Nutzen für die FPGAs/bericht.md>).

<details>
<summary>Measured by others, and how we estimate</summary>

| Measured on one card | Model | Window | tok/s |
|---|---|---:|---:|
| GTX 1660 SUPER, ik_llama.cpp, 92 % of the misses on the CPU | UD-IQ4_XS | short | 41.8 |
| the same, all misses uploaded | UD-IQ4_XS | short | 29.2 |
| GTX 1060 6 GB, patched llama.cpp, DFlash2 | not stated | 256K, short chat | 35-38 |
| 6 GB card, Bantam | UD-IQ2_XXS | 256K, 213K filled | 24.6 |
| 6 GB card, Bantam | UD-IQ2_M | 256K, 213K filled | 21.9 |
| GTX 1660 SUPER, Bantam | UD-IQ3_XXS | 16K | 27-30 |
| i7-5820K + 1 FPGA, no GPU | AitherZeal | 128K | 20.4 |

Sources: [qwen4-turing-lab](https://github.com/luisfelrib/qwen4-turing-lab), [qwen4-6gb](https://github.com/cloudwithax/qwen4-6gb),
[Bantam lab notebook](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md), [TritFabric reports](reports/).

`python3 scripts/estimate_tps.py` prints the calculation:

- **Full window:** 6.5-7.5 ms more per token, from Bantam's runs after taking out the effect of the smaller cache.
- **Newer engine:** reads only the selected cells of a long context ([llama.cpp #33007](https://github.com/ggml-org/llama.cpp/pull/33007)).
  Assumed as good as Bantam's patch, and 2-4 ms faster per token.
- **Two GPUs:** the shared cache holds about a third of the experts at 256K; 87-92 % hits (read off Bantam's curve).
- **GPU:** Bantam's profile of a 1660 SUPER; RTX 2060 counted as equal, GTX 1660 as slower.
- **`--mtp`:** 74-93 % of the guesses are right, as Bantam measured. **`--dflash`** and the CPU's share are not in the estimates.

</details>

## Start

Needs Linux, an NVIDIA GPU (RTX 20 / GTX 16 or newer), the CUDA 12 toolkit, clang, cmake and ninja.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/tritfabric-linux && cd tritfabric-linux
scripts/gpu_driver.sh                    # checks card, driver and toolkit
scripts/bantam.sh build                  # engine 1 (Bantam)
scripts/bantam.sh build-fast             # engine 2 (newer llama.cpp)
scripts/bantam.sh download UD-IQ3_XXS    # ~28 GB
scripts/bantam.sh download dflash2       # small draft model (optional)

CARDS=0 scripts/bantam.sh tune --ctx 262144   # tries the settings, keeps the fastest (CARDS = number of FPGAs)
runs/bantam/start-tuned.sh               # starts that one
```

`tune` tries both engines, where the experts live, `--mtp` and DFlash2, how much the CPU takes over, the CPU socket and the prompt
block size. Every try loads the model again, so it takes a while. For one of two GPUs: `CUDA_VISIBLE_DEVICES=0`.

By hand instead:

```bash
CARDS=0 scripts/bantam.sh run --quant UD-IQ3_XXS --ctx 262144               # one GPU
CARDS=0 ENGINE=fast scripts/bantam.sh run --quant UD-IQ3_XXS --ctx 262144   # newer engine
CARDS=3 scripts/bantam.sh run --quant UD-IQ3_XXS --ctx 262144               # one GPU + 3 FPGAs
CARDS=0 scripts/bantam.sh cluster --ctx 262144 --mtp                        # two GPUs
CARDS=1 scripts/bantam.sh cluster --ctx 262144 --mtp                        # two GPUs + 1 FPGA
CARDS=4 scripts/bantam.sh dual --ctx 65536 --mtp                             # GPUs on port 8080, 4 FPGAs as a second server on 8081
scripts/bantam.sh bench http://127.0.0.1:8080 --with http://127.0.0.1:8081   # both alone, then at the same time
scripts/bantam.sh bench                                        # tok/s of the running server; please send us yours
scripts/bantam.sh bench --fill 200000                                        # the same behind a nearly full window (takes long)
```

`dual` needs AitherZeal and its own FPGA images first: [INSTALLATION.md](INSTALLATION.md#two-servers-gpus-and-boards-side-by-side-dual).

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
| `dual` and `bench --with` against stand-in servers | start, CPU split, stop and measurement work |

Not tested: CUDA, real boards, accepted `--mtp` guesses, a real network.

## More

[GPU + FPGA in detail](docs/bantam.md) · [several boards](docs/multicard.md) · [Linux port](docs/linux.md) · [own server](docs/server.md) ·
[FAQ](docs/faq.md) · [architecture](docs/architecture.md) · [answer quality](reports/quality-benchmarks.md) ·
[original README](docs/README-upstream-windows.md)

**Credits:** [flufy3d/TritFabric](https://github.com/flufy3d/TritFabric) (engine, FPGA design),
[mohamed-rabee3/bantam](https://github.com/mohamed-rabee3/bantam) (35B on a 6 GB card), the Qwen team,
[Aitherium](https://github.com/Aitherium/aitherkvcache), Unsloth, llama.cpp, Xbyak. MIT ([LICENSE](LICENSE)); third-party parts keep
[their own licenses](third_party/README.md).
