# TritFabric Linux: a 35B model on a small GPU and $50 FPGAs

**A used RTX 2060 or GTX 1660 runs the model. Old Microsoft datacenter FPGAs run its experts. No patches to either engine.**

Qwen4-35B-A3B is a mixture-of-experts model: 10,240 small "expert" networks take up most of the file, but each token uses only
8 per layer. That splits well across cheap hardware. The part every token needs fits on a 6 GB GPU. The experts sit in the
FPGAs' own memory, and only small intermediate results travel between the two.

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

> **Read this first:** the original projects were measured on real hardware. What this fork adds has so far run **only in
> simulation**: no real GPU, no real board, no real model file. The tables below keep the two apart.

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

### 1, 2 or 3 FPGAs (estimated for this fork, not measured)

| GPU and model | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---:|---:|---:|
| RTX 2060 / GTX 1660 SUPER, AitherZeal | ~28-32 | ~29-33 | ~30-34 |
| RTX 2060 / GTX 1660 SUPER, UD-IQ3_XXS | ~24-27 | ~27-30 | ~28-32 |
| GTX 1660, AitherZeal | ~25-28 | ~25-28 | ~26-29 |
| GTX 1660, UD-IQ3_XXS | ~22-24 | ~24-27 | ~25-28 |
| Dell R630 without a GPU, AitherZeal (older, rougher) | ~22 | ~26-30 | ~33-38 |

All values in tok/s. What changes with each board:

| | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---|---|---|
| AitherZeal experts on the boards | 68 %, rest on the CPU | **all** | **all** |
| UD-IQ3_XXS expert layers served | 21 of 40, half of their rows on the CPU; rest in the GPU cache | **40 of 40**, 47 % of the rows on the CPU | **40 of 40**, 20 % on the CPU |

**The honest part:** with a GPU, more boards add only a few tok/s, because the GPU's own work is the bottleneck. Bantam alone already
reaches 27-30 tok/s on a 1660 SUPER with UD-IQ3_XXS; there the boards mainly free VRAM and RAM. A GPU plus 3 boards needs 4 PCIe
slots: check your server before buying.

### Cluster: RTX 2060 + GTX 1660 + 1 FPGA (new)

All three work on one UD-IQ3_XXS. Most experts then sit in graphics memory, and one board takes the rest.

```mermaid
flowchart LR
    P[Prompt] --> A["GTX 1660<br/>layers 0-12 with all their experts"]
    A --> B["RTX 2060<br/>layers 13-39, output, experts of 8 layers"]
    B <--> F["1 FPGA 1768<br/>experts of 19 layers"]
    B --> T[Next token]
```

| Setup, UD-IQ3_XXS, 16K context | Estimate, not measured |
|---|---:|
| RTX 2060 + 1 FPGA | ~24-27 tok/s |
| **RTX 2060 + GTX 1660 + 1 FPGA, one PC** | **~30-32 tok/s** |
| RTX 2060 + 1 FPGA, GTX 1660 in a second PC | ~27-31 tok/s |

```bash
# both GPUs in one PC
CARDS=1 scripts/bantam.sh cluster --dry-run      # shows who gets which layers
CARDS=1 scripts/bantam.sh cluster

# GTX 1660 in a second PC: "scripts/bantam.sh build --rpc" on both, the same commit on both
scripts/bantam.sh worker 192.168.1.20            # on the 1660 machine: its own LAN address
CARDS=1 scripts/bantam.sh cluster --rpc 192.168.1.20:50052     # on the machine with the 2060 and the FPGA
```

The planner reads the free memory of each card and works with other GPUs and up to 8 boards too. A token enters and leaves the 1660
only once, so gigabit Ethernet should do. The network link has **no login and no encryption**: use it only in a trusted LAN. The
ternary AitherZeal cannot use the second GPU, because its experts only run on the boards or the CPU.

### With and without an FPGA (UD-IQ3_XXS, 16K context)

| GPU | No FPGA | 1 FPGA |
|---|---:|---:|
| GTX 1660 SUPER | **27-30, measured** | ~24-27 |
| RTX 2060 | ~27-30 | ~24-27 |
| GTX 1660 | ~24-26 | ~22-24 |
| RTX 2060 + GTX 1660, one PC | **~34-36** | ~30-32 |
| RTX 2060 + GTX 1660, one PC, `--mtp` | ~37-46 | not estimated |
| The same with the newer engine (`build-fast`) | **~40-54** | not supported |

In tok/s; everything but the measured value is an estimate. **With one 6 GB card, one FPGA is probably slower than none:** Bantam's
expert cache is quicker than the trip to the board. With two cards the cache wins as well, if the PC has the RAM for all experts
(about 18 GiB). With less RAM, one board is the better home for the experts that do not fit the cards.

**Why two cards help so much:** they share one expert cache. It holds ~56 % of all experts at 16K context instead of ~11 %, so far fewer
have to be uploaded for each token. `--mtp` then drafts one token ahead, with the draft head on the RTX 2060 (cache: ~47 %).

```bash
scripts/bantam.sh build-fast                    # once: a newer llama.cpp, pinned, next to Bantam's
CARDS=0 scripts/bantam.sh cluster --mtp         # fastest plan for RTX 2060 + GTX 1660
scripts/bantam.sh bench                         # in a second terminal: measures the real tok/s
```

**The newer engine** looks up its expert cache inside the GPU graph instead of stopping at the CPU in each of the 40 layers, and it runs
several steps of this model as one GPU job. This needs all experts in pinned RAM (~18 GiB). How much time that saves on these cards is our
assumption (2-4 ms per token). `--mtp` now also predicts repeated text, which is free and helps most when editing code.

### Drafting with the model's own head (`--mtp`, new)

UD-IQ3_XXS ships a small draft model that guesses the next token, so one pass can yield two. Its experts now go to the boards too:

```bash
CARDS=3 scripts/bantam.sh run --quant UD-IQ3_XXS --mtp
```

**Its speed gain is unknown.** Bantam measured +4 to +15 % with the draft experts on the GPU (same cache size), and a loss with them
on the CPU. It has only run here with simulated boards and a random-weight model, where no draft was accepted, so the path for
accepted drafts is untested. AitherZeal has no draft head.

<details>
<summary>Where the estimates come from</summary>

`python3 scripts/estimate_tps.py` prints the whole calculation (also for 4 boards). Time per token with 3 boards:

| Part | Basis | AitherZeal | UD-IQ3_XXS |
|---|---|---:|---:|
| Everything but the experts, RTX 2060 / 1660 SUPER | Bantam's measured profile of a 1660 SUPER | ~20 ms | ~20 ms |
| Experts on the boards | cycles measured on a real board by TritFabric's author | ~5.3 ms | ~7.6 ms |
| Handoffs between GPU, CPU and boards | assumed, 0.1-0.2 ms per layer | 4-8 ms | 4-8 ms |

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

**5. GPU over the network.** Works with llama.cpp's RPC, so the GPU can sit in another machine. Use 10 Gbit/s or faster, and only
a trusted network: RPC has no login and no encryption.

**6. RTX 2060 setup.** `scripts/gpu_driver.sh` recognises the RTX 2060 and GTX 1660 cards, checks the NVIDIA driver and CUDA toolkit,
and can install the driver on Ubuntu. The driver itself is NVIDIA's.

## Which GPU?

| | RTX 2060 | GTX 1660 SUPER | GTX 1660 |
|---|---:|---:|---:|
| VRAM | 6 GB (also sold with 12 GB) | 6 GB | 6 GB |
| Memory bandwidth | 336 GB/s | 336 GB/s | 192 GB/s |
| Bantam alone, UD-IQ3_XXS | no measurement known to us | **27-30 tok/s, measured** | no measurement known to us |
| + 3 FPGAs, AitherZeal (estimate) | ~30-34 tok/s | ~30-34 tok/s | ~26-29 tok/s |
| + 3 FPGAs, UD-IQ3_XXS (estimate) | ~28-32 tok/s | ~28-32 tok/s | ~25-28 tok/s |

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
| Two stand-in GPUs with a shared expert cache, with and without `--mtp`, old and new engine | **16 of 16 tokens identical** |
| The cluster with a board and `--mtp` | 8 tokens identical, then a near tie ended the comparison |
| UD-IQ3 experts on 1, 2 or 3 simulated boards, with and without CPU rows | bit-identical to each other |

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
