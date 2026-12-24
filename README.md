# TritFabric Linux: a 35B model on small GPUs and $50 FPGAs

**Run Qwen4-35B-A3B on a used RTX 2060 or GTX 1660, on both together, or with old Microsoft datacenter FPGAs.**

| Your hardware | Fastest setup | tok/s |
|---|---|---:|
| One GTX 1660 SUPER | GPU only (Bantam) | **27-30, measured** |
| RTX 2060 + GTX 1660, 18 GiB RAM or more | [both GPUs, no FPGA](#two-gpus-no-fpga-the-fastest-setup) | ~40-54, estimate |
| RTX 2060 + GTX 1660, less RAM, 1 FPGA | [both GPUs + the board](#two-gpus--1-fpga) | ~30-32, estimate |
| Server without a GPU, 1 to 3 FPGAs | [AitherZeal on the boards](#1-2-or-3-fpgas) | ~22 to 33-38, estimate |

> **Read this first:** the original projects were measured on real hardware. What this fork adds has so far run **only in
> simulation**: no real GPU, no real board, no real model file. Every estimate is marked as one.

## How it works

Qwen4-35B-A3B is a mixture-of-experts model: 10,240 small "expert" networks take up most of the file, but each token uses only
8 per layer. The part that every token needs fits on a 6 GB GPU. The experts can wait in RAM, with the popular ones cached on the GPU,
or sit in the FPGAs' own memory. With FPGAs, only small intermediate results travel:

```mermaid
flowchart LR
    P[Prompt] --> G
    subgraph G["RTX 2060 / GTX 1660: Bantam (llama.cpp)"]
        A[Attention, router, KV cache, output]
    end
    G -- "8 KB per layer" --> F
    subgraph F["1 to 4 FPGA 1768 boards"]
        E[Experts in 4.5 GB DDR4 per board]
    end
    F -- "64 KB per layer" --> G
    G --> T[Next token]
```

## Tokens per second

### Measured, by the original authors

| Setup | Model | Context | Decode |
|---|---|---:|---:|
| 2014 i7-5820K, CPU only | AitherZeal (ternary) | 64K | 15.3 tok/s |
| Same PC + 1 FPGA | AitherZeal | 64K | **20.9 tok/s** |
| Same PC + 1 FPGA, n-gram speculation | AitherZeal | 64K | **30.4 tok/s** |
| Same PC + 1 FPGA | AitherZeal | 128K | 20.4 tok/s |
| GTX 1660 **SUPER**, Bantam, no FPGA | UD-IQ3_XXS | 16K | **27-30 tok/s** |

Sources: [TritFabric](https://github.com/flufy3d/TritFabric) (Windows, [reports](reports/)) and
[Bantam](https://github.com/mohamed-rabee3/bantam) ([lab notebook](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md)).

### Two GPUs, no FPGA: the fastest setup

RTX 2060 + GTX 1660 in one PC, UD-IQ3_XXS, 16K context. All estimates:

| | tok/s |
|---|---:|
| RTX 2060 alone, for comparison | ~27-30 |
| Both, shared expert cache | ~34-36 |
| + `--mtp` (guesses the next token) | ~37-46 |
| + newer engine (`build-fast`) | **~40-54** |

```bash
scripts/bantam.sh build-fast                    # once: a newer llama.cpp, pinned, next to Bantam's
CARDS=0 scripts/bantam.sh cluster --mtp
scripts/bantam.sh bench                         # in a second terminal: measures the real tok/s
```

- **Shared cache:** two cards hold ~56 % of all experts instead of ~11 % on one, so far fewer are uploaded per token. All experts wait in
  RAM: about 18 GiB in total.
- **`--mtp`:** the model's own small draft head guesses the next token, and repeated text is predicted for free. Good for code, weaker for prose.
- **Newer engine:** it looks up the cache inside the GPU graph instead of stopping at the CPU in each of the 40 layers. The 2-4 ms per token
  this should save are our assumption.

### Two GPUs + 1 FPGA

For PCs without the RAM for all experts. Most experts sit in graphics memory, and the board takes the rest.

```mermaid
flowchart LR
    P[Prompt] --> A["GTX 1660<br/>layers 0-12 with all their experts"]
    A --> B["RTX 2060<br/>layers 13-39, output, experts of 8 layers"]
    B <--> F["1 FPGA 1768<br/>experts of 19 layers"]
    B --> T[Next token]
```

| UD-IQ3_XXS, 16K context | Estimate |
|---|---:|
| One PC | ~30-32 tok/s |
| GTX 1660 in a second PC | ~27-31 tok/s |

```bash
CARDS=1 scripts/bantam.sh cluster --dry-run      # shows who gets which layers
CARDS=1 scripts/bantam.sh cluster

# GTX 1660 in a second PC: "scripts/bantam.sh build --rpc" on both, the same commit on both
scripts/bantam.sh worker 192.168.1.20            # on the 1660 machine: its own LAN address
CARDS=1 scripts/bantam.sh cluster --rpc 192.168.1.20:50052     # on the machine with the 2060 and the FPGA
```

The planner reads the free memory of each card and splits the layers itself. A token enters and leaves the second PC only once, so gigabit
Ethernet should do. The link has **no login and no encryption**: trusted LAN only. AitherZeal cannot use a second GPU, because its experts
only run on the boards or the CPU.

### 1, 2 or 3 FPGAs

With at most one GPU. All estimates, in tok/s:

| GPU and model | No FPGA | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---:|---:|---:|---:|
| RTX 2060 / GTX 1660 SUPER, UD-IQ3_XXS | 27-30 (SUPER: measured) | ~24-27 | ~27-30 | ~28-32 |
| RTX 2060 / GTX 1660 SUPER, AitherZeal | - | ~28-32 | ~29-33 | ~30-34 |
| GTX 1660, UD-IQ3_XXS | ~24-26 | ~22-24 | ~24-27 | ~25-28 |
| GTX 1660, AitherZeal | - | ~25-28 | ~25-28 | ~26-29 |
| Dell R630 without a GPU, AitherZeal (older, rougher) | - | ~22 | ~26-30 | ~33-38 |

**The honest part:** with a GPU, boards add little, because the GPU's own work is the bottleneck. For UD-IQ3_XXS on one 6 GB card, one
board is probably slower than none: Bantam's expert cache beats the trip to the board. The boards pay off for AitherZeal, without a GPU,
or when RAM is short.

`--mtp` also works with boards (`CARDS=3 scripts/bantam.sh run --quant UD-IQ3_XXS --mtp`); we have no estimate for that.

<details>
<summary>Where the estimates come from</summary>

`python3 scripts/estimate_tps.py` prints the whole calculation, also for 4 boards and the two-GPU setups. Time per token with one GPU and 3 boards:

| Part | Basis | AitherZeal | UD-IQ3_XXS |
|---|---|---:|---:|
| Everything but the experts, RTX 2060 / 1660 SUPER | Bantam's measured profile of a 1660 SUPER | ~20 ms | ~20 ms |
| Experts on the boards | cycles measured on a real board by TritFabric's author | ~5.3 ms | ~7.6 ms |
| Handoffs between GPU, CPU and boards | assumed, 0.1-0.2 ms per layer | 4-8 ms | 4-8 ms |

The two-GPU numbers assume that 92-96 % of the experts come from the cache; Bantam measured 73 % with 11 % of the experts cached and 87 %
with 22 %. For `--mtp` they use Bantam's measured hit rates of the draft head, 74 % for prose and 93 % for code. On one card with a small
cache, Bantam gained only 4-15 % that way.

An earlier version of this README claimed ~30-40 tok/s for a GTX 1660. That assumed too fast a GPU and too fast a 4-bit engine on the
boards. The RTX 2060 is counted like the 1660 SUPER: same memory bandwidth, and the extra compute does not help where the time goes.
Ran it? Please open an issue with your numbers.

</details>

## What this fork changed

**1. Bantam computes everything but the experts.** [Bantam](https://github.com/BenediktChlopik/bantam) is an unmodified git
submodule. TritFabric plugs in as an external llama.cpp backend, so there is no patch that could conflict.
`scripts/bantam.sh update` pulls a newer Bantam and rolls back if it does not build or does not accept the plugin.

**2. Ordinary 3-bit models on the FPGAs.** The boards were built for one ternary model. Unsloth's UD-IQ3_XXS experts now run on
them too, without a new bitstream: the 3-bit weight levels line up almost exactly with the boards' existing 4-bit engine.
IQ3_S converts practically without loss, IQ3_XXS weights change by about 1.9 %.

**3. More than one board, evenly loaded.** For UD-IQ3_XXS every expert is cut by rows across all boards, so no board waits for another,
and an expert's second half starts as soon as its first half is back. What the boards cannot hold, the CPU computes at the same time.
In the speed model this cuts the gap to the ternary model from 4-5 tok/s to 1-2.

| Boards | AitherZeal experts on the boards | UD-IQ3_XXS layers served | of which rows on the CPU |
|---:|---:|---:|---:|
| 1 | 68 % | 21 of 40 | 50 % |
| 2 | **100 %** | **40 of 40** | 47 % |
| 3 | 100 % | **40 of 40** | 20 % |
| 4 | 100 % | **40 of 40** | none |

**4. Linux.** The original runs on Windows with its own driver. This fork uses the kernel's standard VFIO interface.

**5. GPU over the network.** Through llama.cpp's RPC a GPU can sit in another machine. As a second GPU (`cluster`) gigabit should do. If the
only GPU is remote, every layer crosses the network: use 10 Gbit/s or faster. Trusted networks only.

**6. Several GPUs for one model.** `scripts/bantam.sh cluster` plans the layers for all cards and either shares one expert cache between
them or places experts on GPUs and boards.

**7. RTX 2060 setup.** `scripts/gpu_driver.sh` recognises the RTX 2060 and GTX 1660 cards, checks the NVIDIA driver and CUDA toolkit,
and can install the driver on Ubuntu. The driver itself is NVIDIA's.

## Which GPU?

| | RTX 2060 | GTX 1660 SUPER | GTX 1660 |
|---|---:|---:|---:|
| VRAM | 6 GB (also sold with 12 GB) | 6 GB | 6 GB |
| Memory bandwidth | 336 GB/s | 336 GB/s | 192 GB/s |
| Bantam alone, UD-IQ3_XXS | no measurement known to us | **27-30 tok/s, measured** | no measurement known to us |

All three are Turing cards and use the same build and the same commands. Bantam plans its memory from the VRAM it finds, so the 12 GB
RTX 2060 gets a larger expert cache or context without any setting. We have not run this fork on any of them yet.

## Does it compute the right thing?

Checked with random-weight models that have the real model's shapes, on a CPU build of Bantam with simulated boards:

| Test | Result |
|---|---|
| AitherZeal, experts on the CPU: Bantam + plugin vs. the original engine | **12 of 12 tokens identical** |
| AitherZeal, one simulated board vs. experts on the CPU | bit-identical |
| UD-IQ3 imitation, simulated boards vs. plain Bantam | 9 to 11 of 12 identical, the rest near ties |
| Cluster: two stand-in GPUs (CPU, over RPC) + one simulated board vs. plain Bantam | **16 of 16 tokens identical** |
| Two stand-in GPUs with a shared expert cache (Bantam's engine with and without `--mtp`, newer engine with `--mtp`) | **16 of 16 tokens identical** |
| The cluster with a board and `--mtp` | 8 tokens identical, then a near tie ended the comparison |
| UD-IQ3 experts on 1, 2 or 3 simulated boards, with and without CPU rows | bit-identical to each other |

Not tested: CUDA, the cache lookup inside the GPU graph, accepted drafts (random weights never produce one) and a real network.

## Try it

Needs Linux, an NVIDIA GPU from the RTX 20 / GTX 16 series or newer (6 GB: RTX 2060, GTX 1660), the CUDA 12 toolkit, clang, cmake and
ninja. Start without any FPGA:

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/tritfabric-linux && cd tritfabric-linux
scripts/gpu_driver.sh                                   # checks card, driver and toolkit; "install" sets up the driver on Ubuntu
scripts/bantam.sh build
scripts/bantam.sh download UD-IQ3_XXS                   # ~28 GB
CARDS=0 scripts/bantam.sh run --quant UD-IQ3_XXS        # GPU only, plain Bantam
CARDS=3 scripts/bantam.sh run --quant UD-IQ3_XXS        # later, with 3 boards
```
This starts an OpenAI-compatible server on `http://127.0.0.1:8080/v1`. For board setup, the ternary model, systemd and Docker, see
[INSTALLATION.md](INSTALLATION.md); it is written so that an AI agent can follow it.

**Which model?**

| | AitherZeal (ternary) | UD-IQ3_XXS |
|---|---|---|
| Suits the FPGAs | best: 2 boards hold every expert | good: 4 boards, or 2-3 plus some CPU |
| Answer quality | clearly weaker at code and knowledge ([tests](reports/quality-benchmarks.md)) | closer to the original model |
| Setup | extra split and pack steps, ~16 GB more disk | the downloaded file is used as is |

**Before you buy hardware:** three boards and a GPU need four PCIe slots, plus space, cooling and power for the GPU. Check your
server's manual, or put the GPU into another machine.

## More

| | |
|---|---|
| [docs/bantam.md](docs/bantam.md) | GPU + FPGA: how it works, limits, how to repeat the tests, RPC |
| [docs/multicard.md](docs/multicard.md) | several boards, how the R630 estimates were made |
| [docs/linux.md](docs/linux.md) | the Linux port and VFIO setup |
| [docs/server.md](docs/server.md), [docs/faq.md](docs/faq.md), [docs/architecture.md](docs/architecture.md) | TritFabric's own engine and server (runs without a GPU) |
| [docs/gpu-pool.md](docs/gpu-pool.md) | older GPU code, never compiled, replaced by Bantam |
| [docs/README-upstream-windows.md](docs/README-upstream-windows.md) | the original README |

## Credits

[flufy3d/TritFabric](https://github.com/flufy3d/TritFabric) built the engine, the FPGA design and the measurements this fork stands on.
[mohamed-rabee3/bantam](https://github.com/mohamed-rabee3/bantam) made a 35B model usable on a 6 GB card. Thanks also to the Qwen team
(model), [Aitherium](https://github.com/Aitherium/aitherkvcache) (ternary model), Unsloth (quants), llama.cpp and Xbyak.

TritFabric code and docs are MIT ([LICENSE](LICENSE)); third-party parts keep their own licenses
([third_party/README.md](third_party/README.md)).
