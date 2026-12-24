# TritFabric Linux: a 35B model on a small GPU and $50 FPGAs

**A used GTX 1660 runs the model. Old Microsoft datacenter FPGAs run its experts. No patches to either engine.**

Qwen4-35B-A3B is a mixture-of-experts model: 10,240 small "expert" networks take up most of the file, but each token uses only
8 per layer. That splits well across cheap hardware. The part every token needs fits on a 6 GB GPU. The experts sit in the
FPGAs' own memory, and only small intermediate results travel between the two.

```mermaid
flowchart LR
    P[Prompt] --> G
    subgraph G["GPU: Bantam (llama.cpp)"]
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

### Estimated for this fork, not measured

| Setup | Model | Decode (estimate) |
|---|---|---:|
| Dell R630, 1 / 2 / 3 FPGAs, no GPU | AitherZeal | ~22 / 26-30 / 33-38 tok/s |
| GTX 1660 + 3 FPGAs | AitherZeal | ~30-40 tok/s |
| GTX 1660 + 3 FPGAs | UD-IQ3_XXS | ~25-32 tok/s |

<details>
<summary>Where the GPU + FPGA estimates come from</summary>

Time per token, from memory bandwidth and an assumed handoff cost:

| Part | AitherZeal | UD-IQ3_XXS |
|---|---:|---:|
| GPU reads ~2.1 GB of trunk weights (192 GB/s, ~65 % efficiency assumed) | ~17 ms | ~17 ms |
| 3 boards at 36.4 GB/s read the experts; the busiest board gets ~4 of 8 | ~3 ms | ~6 ms |
| Handoffs between GPU, CPU and boards (0.1-0.2 ms each, assumed) | 4-8 ms | 6-12 ms |
| Experts of the 9 layers that do not fit on 3 boards | none | ~3 ms (guess) |

The handoff cost is the big unknown. For UD-IQ3_XXS the result may be no faster than Bantam alone; what the boards then save is
VRAM and RAM. Ran it? Please open an issue with your numbers.

</details>

## What this fork changed

**1. Bantam computes everything but the experts.** [Bantam](https://github.com/BenediktChlopik/bantam) is an unmodified git
submodule. TritFabric plugs in as an external llama.cpp backend, so there is no patch that could conflict.
`scripts/bantam.sh update` pulls a newer Bantam and rolls back if it does not build or does not accept the plugin.

**2. Ordinary 3-bit models on the FPGAs.** The boards were built for one ternary model. Unsloth's UD-IQ3_XXS experts now run on
them too, without a new bitstream: the 3-bit weight levels line up almost exactly with the boards' existing 4-bit engine.
IQ3_S converts practically without loss, IQ3_XXS weights change by about 1.9 %.

**3. More than one board.** Experts are spread over all cards, so the cards work on every layer in parallel.

| Boards | AitherZeal experts on the boards | UD-IQ3_XXS layers on the boards, at most |
|---:|---:|---:|
| 1 | 68 % | 10 of 40 |
| 2 | **100 %** | 21 of 40 |
| 3 | 100 % | 31 of 40 |
| 4 | 100 % | **40 of 40** |

**4. Linux.** The original runs on Windows with its own driver. This fork uses the kernel's standard VFIO interface.

**5. GPU over the network.** Works with llama.cpp's RPC, so the GPU can sit in another machine. Use 10 Gbit/s or faster, and only
a trusted network: RPC has no login and no encryption.

## Does it compute the right thing?

Checked with random-weight models that have the real model's shapes, on a CPU build of Bantam with simulated boards:

| Test | Result |
|---|---|
| AitherZeal, experts on the CPU: Bantam + plugin vs. the original engine | **12 of 12 tokens identical** |
| AitherZeal, one simulated board vs. experts on the CPU | bit-identical |
| UD-IQ3 imitation, 1 and 3 simulated boards vs. plain Bantam | 11 of 12 identical, one near tie |
| 1, 2 and 3 simulated boards against each other (UD-IQ3) | bit-identical |

## Try it

Needs Linux, an NVIDIA GPU with the CUDA toolkit, clang, cmake and ninja. Start without any FPGA:

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/tritfabric-linux && cd tritfabric-linux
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
| Suits the FPGAs | best: 2 boards hold every expert | good: 4 boards for all layers |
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
