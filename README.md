# TritFabric Linux: a 35B model on small GPUs and $50 FPGAs

Runs Qwen4-35B-A3B on a used RTX 2060 or GTX 1660, on both together, or with old Microsoft FPGA 1768 boards.
Also runs [Muse Glimmer 1.5 30B](docs/muse.md).

**Status:** tested only in simulation so far. No real GPU, board or model file has been used with this fork yet.

> **UD-IQ3_XXS with FPGAs:** the bitstream refused one matrix size of this path. Fixed in simulation, not tested on a real board ([details](docs/muse.md#experts-of-ud-iq3_xxs-on-real-boards)).

## Which setup fits?

| You have | Use | Why |
|---|---|---|
| **One or two GPUs** | [`strata`](#start) | the fastest by estimate: 55-79 tok/s with both cards, 69-98 for code |
| **GPUs + one board** | `dual --strata` | chat on the GPUs, a second model on the board at the same time |
| Several people, one model | `serve --users N` | everybody gets the same share of the speed |
| GPUs and boards in the same chat | `cluster --mtp` with `CARDS=1` | slower than `strata` without a board; not tested on a real board |
| Muse Glimmer 1.5 30B | `muse` | a dense model; the FPGAs help even a single chat |
| Only boards | `start_server.sh` | works without a GPU, with the weaker AitherZeal model |

Not sure? Start without FPGAs and let `strata tune` find the settings ([Start](#start)).

**Only one board?** It does not speed up a single chat on two GPUs noticeably. Use it as a second server ([why](#what-the-fpgas-are-good-for)).

## Speed estimates with a 256K window (tok/s)

> **Estimates, not measurements.** UD-IQ3_XXS (3-bit).

**Strata, no FPGA**

| GPU | New chat | Code | Window full | Code, full |
|---|---:|---:|---:|---:|
| **RTX 2060 + GTX 1660** | **55-79** | **69-98** | 48-69 | 60-86 |
| RTX 2060 | 43-62 | 54-77 | 39-55 | 48-69 |
| GTX 1660 | 34-48 | 42-60 | 30-43 | 37-54 |

- Nobody has published a run with these cards. A laptop RTX 3060 (6 GB, about as fast as a 2060) reached 54-75
  ([report](https://github.com/niko1221/strata/issues/9394)). `scripts/estimate_strata.py` prints the calculation.
- A full 256K window costs about 13 %: only the last 32K tokens stay on the card, and only part of the window is read per word.
  `strata tune` tries the speed switches; `--kv q4_0` halves the window's memory and changes answers a little.

**llama.cpp** (needed for boards in the same chat). New chat / window nearly full.

| GPU | No FPGA | With FPGA |
|---|---:|---:|
| **2060 + 1660, newer engine, `--mtp`** | **37-47** / 30-38 | 45-57 / 35-45 † |
| ↳ writing code | **41-47** / 34-38 | 50-57 / 39-45 † |
| 2060 + 1660, newer engine | 35-39 / 28-31 | - |
| 2060 + 1660, Bantam's engine, `--mtp` | 35-41 / 29-34 | 39-46 / 31-38 |
| ↳ writing code | 39-41 / 32-34 | 43-46 / 35-38 |
| RTX 2060 or 1660 SUPER | 24-25 / 20-21 | 1: 24-27 / 20-23, 3: 26-29 / 22-24 |
| GTX 1660 | 21-22 / 18-19 | 1: 22-24 / 19-21, 3: 23-25 / 20-22 |

**AitherZeal** (ternary, weaker answers, made for the FPGAs)

| GPU | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---:|---:|---:|
| RTX 2060 / 1660 SUPER | 28-32 / 23-26 | 29-33 / 24-27 | 30-34 / 24-28 |
| GTX 1660 | 25-28 / 21-24 | 25-28 / 21-24 | 26-29 / 22-24 |
| None (Dell R630, rougher, full window) | 21 | 25-29 | 32-37 |

- Code is faster only with `--mtp` (1.93 instead of 1.74 accepted tokens per step). All other rows are the same for code.
- **†** Needs our patch in the newer engine; never run. The FPGA paths are tested only in simulation. A 4th board does not help UD-IQ3.
- A long prompt takes a while (213K tokens: about 14 minutes on a 6 GB card, Bantam); later turns reuse it.
- **PCIe slots:** a GPU plus 3 boards needs 4, two GPUs plus 4 boards need 6.

## What the FPGAs are good for

**With today's bitstream they do not make a single chat much faster.** They compute only the experts (5-9 ms of a 30-37 ms token) and take turns
with the GPU. A [new core](#new-fpga-core-the-whole-model-on-the-boards) is in work.

**A second user or background agent:** `dual --strata` runs one server on the GPUs and one on the boards.

| New chats, at most | GPUs (Strata) | Boards (AitherZeal) | Both |
|---|---:|---:|---:|
| **1 board** | 55-79 | 20-21 (measured without GPU) | 75-100 |
| 2 boards | 55-79 | 26-30 | 81-109 |
| 3 boards | 55-79 | 33-38 | 88-117 |

Both share CPU and RAM (about 43 GiB), so the sums are upper limits. AitherZeal answers worse
([comparison](docs/faq.md#is-this-a-1-bit-model-how-good-is-it)).

**Muse Glimmer 1.5 30B** is where the boards help most, because it does not fit the GPUs: 3-5 tok/s without boards, 5 with one, 9 with four
([details](docs/muse.md)).

**A faster GPU instead?** Others report [155-314 tok/s](https://github.com/feveromo/qwen4-3090) on a used RTX 3090 (about 925 EUR, December 2026).

Research: [first round, German](<research_notes/Mehr Nutzen für die FPGAs/bericht.md>) ·
[uses for the boards](<reports/FPGA uses in the inference engine.md>) ·
[architectures for speed and sharing](<reports/FPGA architectures for throughput and sharing.md>)

<details>
<summary>Measured by others</summary>

| One card | Model | Window | tok/s |
|---|---|---|---:|
| GTX 1660 SUPER, ik_llama.cpp, 92 % of misses on CPU | UD-IQ4_XS | short | 41.8 |
| the same, all misses uploaded | UD-IQ4_XS | short | 29.2 |
| GTX 1060 6 GB, patched llama.cpp, DFlash2 | not stated | 256K, short chat | 35-38 |
| 6 GB card, Bantam | UD-IQ2_XXS | 256K, 213K filled | 24.6 |
| 6 GB card, Bantam | UD-IQ2_M | 256K, 213K filled | 21.9 |
| GTX 1660 SUPER, Bantam | UD-IQ3_XXS | 16K | 27-30 |
| i7-5820K + 1 FPGA, no GPU | AitherZeal | 128K | 20.4 |

Sources: [qwen4-turing-lab](https://github.com/luisfelrib/qwen4-turing-lab), [qwen4-6gb](https://github.com/cloudwithax/qwen4-6gb),
[Bantam lab notebook](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md), [TritFabric reports](reports/).
How the llama.cpp estimates are calculated: `scripts/estimate_tps.py`.

</details>

## Start

| | Needed |
|---|---|
| System | x86-64 Linux (built on Ubuntu 24.04), CPU with AVX2 |
| GPU | NVIDIA RTX 20 / GTX 16 or newer, driver 525.60.13 or newer, CUDA 12 toolkit |
| Tools | clang 17 or newer, cmake, ninja, git, Python 3, aria2 |
| RAM | 32 GB; about 43 GiB for `dual` |
| Disk | SSD with ~28 GB for UD-IQ3_XXS, 23.5 GB for AitherZeal, 15.7 GB for Muse |

### GPUs: Strata

[Strata](https://github.com/Niko1221/Strata) (MIT) is an engine written for this kind of model. This repository fetches a fixed version of it, unchanged, and
starts it with settings for small cards: the faster card computes the model, the slower one holds experts or takes over some layers.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/tritfabric-linux && cd tritfabric-linux
scripts/bantam.sh download UD-IQ3_XXS    # ~28 GB
scripts/bantam.sh strata setup           # engine and prepared model, ~20 GB more; no CUDA toolkit needed
scripts/bantam.sh strata run             # 256K window, http://127.0.0.1:8080/v1

scripts/bantam.sh strata tune            # about an hour: tries cards, drafts and speed switches, keeps what is faster
scripts/bantam.sh strata check           # do the chosen switches leave the answers unchanged?
runs/strata/start-tuned.sh               # starts the fastest
CARDS=1 scripts/bantam.sh dual --strata  # the same with one board as a second server on port 8081
```

Needs driver 580 or newer, 32 GB of RAM and an SSD. Everything is in `runs/strata`; deleting that folder removes it.
Every step with its check: [INSTALLATION.md](INSTALLATION.md#7a-nvidia-gpus-with-strata-recommended-for-gpus).

### GPUs: llama.cpp

```bash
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

### By hand

```bash
CARDS=0 scripts/bantam.sh run --quant UD-IQ3_XXS --ctx 262144               # one GPU
CARDS=0 ENGINE=fast scripts/bantam.sh run --quant UD-IQ3_XXS --ctx 262144   # newer engine
CARDS=3 scripts/bantam.sh run --quant UD-IQ3_XXS --ctx 262144               # one GPU + 3 FPGAs
CARDS=0 scripts/bantam.sh cluster --ctx 262144 --mtp                        # two GPUs
CARDS=1 scripts/bantam.sh cluster --ctx 262144 --mtp                        # two GPUs + 1 FPGA
CARDS=4 scripts/bantam.sh dual --ctx 65536 --mtp                             # GPUs on port 8080, 4 FPGAs as a second server on 8081
CARDS=4 scripts/bantam.sh muse --ctx 16384                                   # Muse Glimmer 1.5 30B, first: download muse
scripts/bantam.sh bench http://127.0.0.1:8080 --with http://127.0.0.1:8081   # both alone, then at the same time
scripts/bantam.sh bench                                        # tok/s of the running server; please open an issue with yours
scripts/bantam.sh bench --fill 200000                                        # the same behind a nearly full window (takes long)
```

The server speaks the OpenAI API on `http://127.0.0.1:8080/v1`:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":64}'
```

Docker and systemd: [INSTALLATION.md](INSTALLATION.md), written so that an AI agent can follow it.

### Several users

```bash
scripts/bantam.sh users add anna                                          # prints anna's key; one per person
CARDS=0 Q4_HOST=192.168.1.10 scripts/bantam.sh serve --users 4 --mtp      # your LAN address; port 8080
```

Everybody uses `http://192.168.1.10:8080/v1` with their own key (OpenAI API).

- Everyone gets an equal share. The speed is shared, not multiplied; measure with `scripts/bantam.sh bench --users 4`.
- While someone sends a long text, the others keep about half their speed (simulated: 55 % instead of 12 %).
- `--ctx` is per person (default 16384). Trusted LAN, VPN or HTTPS proxy only: there is no encryption.
- After an update run `scripts/bantam.sh build-fast` again.

### FPGAs

1. Get the bitstream: it is not in this repository, but in the [original project's releases](https://github.com/flufy3d/TritFabric/releases)
   as `tf_shell-175MHz.sof.zip`. Load `tf_shell.sof` into every board over JTAG, then reboot warm. Our scripts never program a board
   ([FAQ](docs/faq.md#the-fpga-1768-card)).
2. Turn on VT-d and "MMIO above 4 GB" in the BIOS and add `intel_iommu=on iommu=pt` to the kernel command line.
3. `sudo scripts/setup_linux_fpga.sh` hands the boards to the server. Every board must show `link 8.0 GT/s PCIe x8`.
4. **Muse** needs nothing more: its weights are sent to the boards at every start. UD-IQ3_XXS works the same way.
5. **`dual` and boards without a GPU** need AitherZeal and packed images. Packing needs the measured expert ranking `hotness_3domain.json`,
   which is **not in this repository** ([how it was measured](reports/m2b-expert-hotness.md)).

Every step with its check: [FPGA setup](INSTALLATION.md#6-optional-fpga-1768-boards) ·
[`dual`](INSTALLATION.md#two-servers-gpus-and-boards-side-by-side-dual).

### Laptop as a third GPU

For example a Legion 5 with RTX 2060: `scripts/bantam.sh worker <its address>` there, `--rpc <address>:50052` here
([steps](INSTALLATION.md#a-laptop-with-a-gpu-as-second-machine-eg-lenovo-legion-5-rtx-2060-6-gb)). It can also make things slower, so let
`tune --rpc ...` compare. The link has no login and no encryption: trusted LAN only.

## How it works

The model has 10,240 small "expert" networks and uses 8 per layer for each token. The GPU computes everything else; the experts sit on the GPUs,
in RAM or in the FPGAs' memory.

What this fork adds to [TritFabric](https://github.com/flufy3d/TritFabric):

- GPU support through [Bantam](https://github.com/BenediktChlopik/bantam) (unpatched submodule) and Strata for RTX 20 / GTX 16.
- 3-bit models on the FPGAs without a new bitstream; the weights change a little
  ([numbers](docs/bantam.md#ud-iq3_xxs-and-other-ordinary-quants)).
- Several boards and GPUs for one model, planned automatically.
- Linux (VFIO), several users (`serve`) and two servers side by side (`dual`).

## Tests

With random-weight models of the real shape, simulated boards and CPU processes as GPUs, the output matches plain llama.cpp or the original engine
(all tokens, or up to a near tie). Strata compiles for these cards but has not run.
**Not tested:** CUDA, real boards, accepted `--mtp` guesses, a real network.

```bash
for t in tune users bench spec_matrix cache_sim dual strata; do python3 tests/bantam/${t}_check.py; done   # no model, GPU or board
```

## Measuring and analysis tools

```bash
scripts/bantam.sh bench --runs 3 --german --json result.json   # median and range, draft acceptance, every run saved
scripts/bantam.sh cpu-speed                                    # how fast the CPU can help the boards
python3 scripts/cache_sim.py sim TRACE --cache 22%             # expert cache policies on a router trace (docs/bantam.md)
python3 scripts/count_launches.py --help                       # GPU kernel launches per token, without a GPU
python3 scripts/estimate_bitstream.py                          # what a new FPGA bitstream could gain
python3 scripts/estimate_strata.py                             # speed model for Strata, compared with published runs
```

Which drafts work together with the boards: [table](docs/bantam.md#which-combinations-work-scriptsbantamsh-cluster).

## Problems?

| What you see | What to do |
|---|---|
| `tune` prints `failed` for a setting | normal for settings that do not fit; the last log is `runs/bantam/tune.log` |
| Out of GPU memory | smaller `--ctx`, or use less of a card: `cluster --vram CUDA0=5000` |
| Very slow answers | model on a hard disk or too little RAM: use an SSD, close other programs |
| `no 1172:E003 device found` | bitstream not loaded, or no warm reboot afterwards |
| `IOMMU inactive` | VT-d is off or the kernel option is missing |
| `dual`: the GPU server gets much slower | fewer CPU cores for the boards: `--board-cores N` |

More: [troubleshooting](INSTALLATION.md#9-troubleshooting).

## TODO: more tok/s

All gains are estimates; nothing has run on a real GPU or board. They do not simply add up.

| Upgrade | tok/s now -> possible | State |
|---|---|---|
| Strata instead of llama.cpp | 37-47 -> 55-79, code 41-47 -> 69-98 | built, needs your PC |
| Strata speed switches (`strata tune`) | not estimated | built, needs your PC |
| Board as second server (`dual --strata`) | +20 for a second request, 0 for the first | built, needs your PC |
| [New core](#new-fpga-core-the-whole-model-on-the-boards) | see below | in work |
| CPU share for Muse, 1 / 2 / 4 boards | 3.2-3.6 -> 4.9-5.0 / 5.5-5.6 -> 6.7-6.8 / 8.4-8.5 -> 9.1-9.3 | built, simulated |
| More of `down` on the CPU (UD-IQ3), 3 / 4 boards | 26-29 -> 29-33 / 25-27 -> 30-33 (CPU at 30 GB/s) | built, simulated |
| llama.cpp: all ten kernel fusions ([why](docs/gpu-launches.md)) | 36-42 -> at best 39-53; slower than Strata | idea |

**Measure first**

- [ ] GPUs alone: `strata run`, `strata tune`, `bench --runs 3 --json`, `bench --fill 200000`.
- [ ] `scripts/bantam.sh cpu-speed`: how much the CPU can take over from the boards.
- [ ] One real board, then several.
- [ ] DFlash2 acceptance and tok/s; how much the two `dual` servers slow each other (`bench --with`).

### Several users: what could be done

Total tok/s of all users, estimated ([report](<reports/FPGA architectures for throughput and sharing.md>)).

| Qwen4, 4 boards | 1 user | 2 users | 4 users |
|---|---:|---:|---:|
| Strata `--parallel`, no boards | 55-79 | 56-81 | 66-100 |
| New core, prose | 45-57 | 61-80 | 83-119 |
| New core, code | 82-101 | 101-132 | 102-146 |
| New core + GPU experts, prose | 56-73 | 82-116 | 106-167 |
| New core + GPU experts, code | 112-146 | 135-191 | 130-205 |

| Muse, 2 / 3 / 4 boards | 1 user | 4 users | 8 users |
|---|---:|---:|---:|
| Today's bitstream, several slots | 5.5 / 7.2 / 8.5 | 16-17 / 19-21 / 21-24 | 17-19 / 20-23 / 23-27 |
| New engine, 8 tokens per pass | 7.7 / 9.5 / 10.8 | 20-23 / 23-26 / 25-29 | 27-34 / 30-37 / 31-40 |

- [ ] **Muse with several slots** (today `muse` starts one). No new bitstream. Effort: days. Cheapest large gain.
- [ ] **Measure Strata `--parallel 2`.** It mainly shortens waiting. On a similar model and a 12 GB card others got little more total speed
  than one at a time with drafts (0.99-1.15x, [source](https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md)).
- [ ] **Four user slots in the new core**, designed in from the start. More users add little; 4 boards alone hold about 6 at 16K.

### Other ideas for the boards

| Idea ([report](<reports/FPGA uses in the inference engine.md>)) | Gain |
|---|---|
| Boards check drafts of repeated text | not estimated with GPUs; without: 20.87 -> 30.35 on repetitive text (measured by others) |
| Sparse-attention search on 4 boards (256K) | at most about +5 % |
| DFlash2 draft model on 4 boards | at most about +8 %, likely none |
| Read long prompts with the boards | answers no faster; reading 0.8-1.5x |
| Paused chats or n-gram table in board memory | only room (about 13 GiB of RAM) |
| Embeddings, vision, speech on a spare board | nothing for the chat |

Not worth it: passing layers from board to board, different roles per board, 16 tokens per pass, a better experts-only bitstream (+9-17 %,
[why](docs/bitstream-decision.md)), output layer, KV offload, sampling, router prediction.

### New FPGA core: the whole model on the boards

Today the boards read 0.22 of the 2.3 GB of weights per token. The new core computes everything on the boards and checks 8 guessed tokens per pass
over the weights, because DDR4 is the limit. The RTX 2060 guesses (DFlash2). It reads UD-IQ3_XXS as it is in the file.

| Estimate (tok/s), 16K window | Prose | Code | Math |
|---|---:|---:|---:|
| 4 boards, GPU only guesses | 45-57 | 82-101 | 121-150 |
| the same, non-expert weights at 4 bits (slightly weaker) | 54-69 | 93-117 | 138-173 |
| **4 boards + both GPUs compute hot experts** † | 56-73 | 112-146 | 166-217 |
| 3 boards, the same † | 46-60 | 93-121 | 138-179 |
| 2 boards, the same † | 35-44 | 71-90 | 105-134 |

- **Against Strata alone** (55-79 prose, 69-98 code) it pays off only with 3-4 boards, and only for code and math.
- **Simulated, not measured:** 4 boards need 17.6 ms for experts and 13.6 ms for the rest per 8 tokens at 200 MHz.
- **†** The GPU program does not exist. 4 boards hold the model at 128K, not 256K.

<details>
<summary>Where the time goes and what changes it</summary>

One step of 8 tokens, ms (`scripts/estimate_newcore.py`):

| Setup | Experts | Other weights | Output | Guessing | Rest | Total |
|---|---:|---:|---:|---:|---:|---:|
| 4 boards | 17.5 | 12.7 | 3.0 | 4.1 | 2.5 | 39.6 |
| 3 boards | 23.4 | 16.9 | 3.9 | 4.1 | 3.0 | 51.3 |
| 4 boards + GPUs † | 7.9 | 12.7 | 1.4 | 4.1 | 2.5 | 28.4 |
| 3 boards + GPUs † | 8.7 | 16.9 | 1.5 | 4.1 | 3.0 | 34.3 |

Code, 4 boards, middle assumptions (94 tok/s):

| Change | tok/s |
|---|---:|
| GPUs also compute hot experts † | 132 |
| Non-expert weights at 4 bits | 108 |
| Guessing in 2 ms | 99 |
| 256K window | 90 |
| Board exchange 10 us slower | 89 |
| Only 60 % of the DDR4 speed | 62 |

</details>

- [ ] **0. Compare first:** `scripts/bantam.sh strata run`, then `scripts/bantam.sh bench`. If that is already fast enough, stop here
  ([how](INSTALLATION.md#before-the-new-fpga-core-three-measurements)).
- [x] **1. Speed model and design:** `python3 scripts/estimate_newcore.py`, [design](fpga/rtl/nc/README.md).
- [ ] **2. Probe bitstream** for one board: 8 tokens per pass over the weights. **Goal:** at least 30 GB/s with IQ3_XXS. Built and simulated (all formats bit-exact, 37 GB/s
  at 200 MHz); still needs a Quartus build and a board.
- [ ] **3. Board-to-board exchange** without the CPU in between. **Goal:** below 10 us. The test works with today's bitstream and two boards:
  `build-linux/nc_probe --p2p`.
- [ ] **4. Building blocks** in simulation, each checked against a reference:
  - [x] matrix unit, board-to-board exchange, hyper-connections with norms, activation functions, 8-bit quantizer
  - [x] all weight formats of UD-IQ3_XXS, twice the weights per cycle for experts
  - [x] router and experts: a complete expert layer
  - [x] linear attention next to the matrix unit, on the same DDR4; weights read ahead (**gain, simulated:** about 6 ms of 40 per step against one
    thing after the other)
  - [x] GPUs as helpers: the boards' side
  - [ ] sparse attention, output, sequencer with its compiler, second PCIe window in the shell
- [ ] **5. GPU program for the most used experts**, a kernel that stays on the GPU. **Gain (estimate):** code 82-101 → 112-146 tok/s with 4 boards.
- [ ] **6. One whole layer** in simulation, same numbers as the reference.
- [ ] **7. All 40 layers** on one board, then 2 to 4 boards.
- [ ] **8. Quality:** weights outside the experts at 4 bits instead of 6 and 8. **Gain (estimate):** code 82-101 → 93-117 tok/s; loss unknown.

Go on after 2 and 3 only if both goals are met. They need Quartus Prime Pro (paid) and a real board.

All 100 work packages: [docs/agent-tasks.md](docs/agent-tasks.md).

## More

[GPU + FPGA in detail](docs/bantam.md) · [Muse Glimmer](docs/muse.md) · [several boards](docs/multicard.md) · [Linux port](docs/linux.md) · [own server](docs/server.md) ·
[FAQ](docs/faq.md) · [architecture](docs/architecture.md) · [answer quality](reports/quality-benchmarks.md) ·
[original README](docs/README-upstream-windows.md)

**Credits:** [flufy3d/TritFabric](https://github.com/flufy3d/TritFabric) (engine, FPGA design),
[mohamed-rabee3/bantam](https://github.com/mohamed-rabee3/bantam) (35B on a 6 GB card), the Qwen team,
[Aitherium](https://github.com/Aitherium/aitherkvcache), Unsloth, llama.cpp, Xbyak. MIT ([LICENSE](LICENSE)); third-party parts keep
[their own licenses](third_party/README.md).
