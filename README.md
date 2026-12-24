# TritFabric Linux: a 35B model on small GPUs and $50 FPGAs

Runs Qwen4-35B-A3B on a used RTX 2060 or GTX 1660, on both together, or with old Microsoft FPGA 1768 boards.

## Speed estimates at 256K context (tok/s)

> **Estimates, not measurements.** This fork has so far run only in simulation: no real GPU, FPGA or model file. The values hold for a
> nearly full 256K window; a short chat is faster.

**UD-IQ3_XXS** (3-bit)

| GPU | No FPGA | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---:|---:|---:|---:|
| RTX 2060 + GTX 1660, `--mtp` | 23-30 | 23-30 | 23-30 | 23-30 |
| RTX 2060 + GTX 1660 | 22-25 | 21-26 | 21-26 | 21-26 |
| GTX 1660 SUPER | 19-22 | 17-20 | 19-22 | 19-23 |
| RTX 2060 | 19-22 | 17-20 | 19-22 | 19-23 |
| GTX 1660 | 17-20 | 16-19 | 17-20 | 18-21 |

**AitherZeal** (ternary, weaker answers, made for the FPGAs)

| GPU | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---:|---:|---:|
| RTX 2060 / GTX 1660 SUPER | 19-23 | 19-24 | 20-24 |
| GTX 1660 | 18-21 | 18-21 | 18-22 |
| None (Dell R630, rougher estimate) | 21 | 25-29 | 32-37 |

- **Reading a long prompt takes a while:** filling 213K tokens took about 14 minutes on a 6 GB card (249 tok/s, measured by Bantam).
- **Use Bantam's engine above 64K.** It has a patch for long contexts; without it Bantam measured 6 instead of 25 tok/s at 256K. The
  newer engine (`build-fast`) does not have that patch, so the launcher picks Bantam there by itself.
- **KV cache:** `q4_0` at 256K, which is the default above 64K. 256K is about the limit of a 6 GB card with the KV on the GPU.
- **Two GPUs** need ~18 GiB of RAM. The boards compute what the expert cache misses; with Bantam's engine that is about a draw.
- **One GPU + one FPGA** is probably slower than the GPU alone. A GPU plus 3 boards needs 4 PCIe slots.

<details>
<summary>Measured by others, and how we estimate</summary>

| Measured | Model | Context | tok/s |
|---|---|---:|---:|
| 6 GB card, Bantam | UD-IQ2_XXS | 256K | 24.6 |
| 6 GB card, Bantam | UD-IQ2_M | 256K | 21.9 |
| GTX 1660 SUPER, Bantam | UD-IQ3_XXS | 16K | 27-30 |
| i7-5820K, CPU only | AitherZeal | 64K | 15.3 |
| + 1 FPGA | AitherZeal | 64K | 20.9 |
| + 1 FPGA | AitherZeal | 128K | 20.4 |

Sources: [TritFabric reports](reports/),
[Bantam lab notebook](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md). Nobody has measured UD-IQ3_XXS at 256K.

- **256K:** the 16K estimate (`python3 scripts/estimate_tps.py`) plus 12-17 ms per token for long-context attention and a smaller expert
  cache. That matches the step Bantam measured with UD-IQ2 models.
- **GPU:** Bantam's profile of a 1660 SUPER. The RTX 2060 counts as equal, the GTX 1660 as 4.7 ms slower.
- **Boards:** cycle counts measured on a real board, plus 4-8 ms per token for handoffs (assumed).
- **Two GPUs:** shared expert cache; `--mtp` draft guesses right 74-93 % of the time, as Bantam measured at short contexts.

</details>

## Start

Needs Linux, an NVIDIA GPU (RTX 20 / GTX 16 or newer), the CUDA 12 toolkit, clang, cmake and ninja.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/tritfabric-linux && cd tritfabric-linux
scripts/gpu_driver.sh                    # checks card, driver and toolkit
scripts/bantam.sh build                  # engine 1 (Bantam)
scripts/bantam.sh build-fast             # engine 2 (newer llama.cpp)
scripts/bantam.sh download UD-IQ3_XXS    # ~28 GB

CARDS=0 scripts/bantam.sh tune --ctx 262144   # tries the settings, keeps the fastest (CARDS = number of FPGAs)
runs/bantam/start-tuned.sh               # starts that one
```

`tune` tries both engines, where the experts live, the draft head (`--mtp`), how much the CPU takes over, the CPU socket and the prompt
block size. Every try loads the model again, so it takes a while. For one of two GPUs: `CUDA_VISIBLE_DEVICES=0`.

By hand instead:

```bash
CARDS=0 scripts/bantam.sh run --quant UD-IQ3_XXS --ctx 262144               # one GPU
CARDS=0 ENGINE=fast scripts/bantam.sh run --quant UD-IQ3_XXS   # newer engine, short contexts only
CARDS=3 scripts/bantam.sh run --quant UD-IQ3_XXS --ctx 262144               # one GPU + 3 FPGAs
CARDS=0 scripts/bantam.sh cluster --ctx 262144 --mtp                        # two GPUs
CARDS=1 scripts/bantam.sh cluster --ctx 262144 --mtp                        # two GPUs + 1 FPGA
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
