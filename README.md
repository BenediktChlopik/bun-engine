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

**Only one board?** It does not make a single chat on two GPUs noticeably faster: its memory delivers 36 GB/s at best, that of the two cards up to 528. It is
worth most as a second server next to them ([why](#what-the-fpgas-are-good-for)).

## Speed estimates with a 256K window (tok/s)

> **Estimates, not measurements.**

**UD-IQ3_XXS** (3-bit) **with Strata**, no FPGA

| GPU | New chat | Code | Window full | Code, window full |
|---|---:|---:|---:|---:|
| **RTX 2060 + GTX 1660** | **55-79** | **69-98** | 48-69 | 60-86 |
| RTX 2060 | 43-62 | 54-77 | 39-55 | 48-69 |
| GTX 1660 | 34-48 | 42-60 | 30-43 | 37-54 |

- **How sure?** Nobody has published a run with these cards. A laptop RTX 3060 with 6 GB, about as fast as an RTX 2060, reached 54 to 75 tok/s
  ([report](https://github.com/niko1221/strata/issues/9394), from our earlier notes). `python3 scripts/estimate_strata.py` prints the calculation.
- **`strata tune`** tries settings that nobody has measured on RTX 20 and GTX 16 yet. What they bring is not in the table.

### Large windows

By this estimate a full 256K window costs only about 13 % of the speed:

- **Only the 32K tokens used last stay on the card**, the others in RAM. That takes 0.7 GB of the card instead of 3.1.
- **Only a part of the window is read** for every word (2,048 places); finding them takes about 3.3 of 26 ms. Two switches make the search
  faster without changing the answer. `strata tune` tries them, and more or less room for the window, behind a prompt of 70,000 tokens.
- `--kv q4_0` stores the window in half the space. It changes the answers a little, so `tune` only tells you what it would bring.

**UD-IQ3_XXS with llama.cpp** (needed for boards in the same chat). First pair: a new chat. Second: the window is nearly full.

| GPU | No FPGA | With FPGA |
|---|---:|---:|
| **RTX 2060 + GTX 1660, newer engine, `--mtp`** | **37-47** / 30-38 | 45-57 / 35-45 † |
| ↳ writing code | **41-47** / 34-38 | 50-57 / 39-45 † |
| RTX 2060 + GTX 1660, newer engine | 35-39 / 28-31 | - |
| RTX 2060 + GTX 1660, Bantam's engine, `--mtp` | 35-41 / 29-34 | 39-46 / 31-38 |
| ↳ writing code | 39-41 / 32-34 | 43-46 / 35-38 |
| RTX 2060 or GTX 1660 SUPER | 24-25 / 20-21 | 1: 24-27 / 20-23, 3: 26-29 / 22-24 |
| GTX 1660 | 21-22 / 18-19 | 1: 22-24 / 19-21, 3: 23-25 / 20-22 |

**Code:** only `--mtp` makes it faster than other text (1.93 instead of 1.74 accepted tokens per step, as measured with Bantam). All other
rows are the same for code. `--dflash` and repeated text when editing (`ngram-mod`) may add more; not estimated.

**AitherZeal** (ternary, weaker answers, made for the FPGAs)

| GPU | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---:|---:|---:|
| RTX 2060 / GTX 1660 SUPER | 28-32 / 23-26 | 29-33 / 24-27 | 30-34 / 24-28 |
| GTX 1660 | 25-28 / 21-24 | 25-28 / 21-24 | 26-29 / 22-24 |
| None (Dell R630, rougher, full window) | 21 | 25-29 | 32-37 |

Code: the same numbers (estimated without a draft model).

- **With FPGA** (UD-IQ3_XXS): fixed in simulation, not tested on a real board. A 4th board does not help: the CPU then has nothing left to compute.
- **†** The boards need our patch in the newer engine; that path has never run. One to three boards are estimated the same there.
- **Reading a long prompt takes a while:** 213K tokens took about 14 minutes on a 6 GB card (Bantam). Later turns reuse it.
- **KV cache:** `q4_0` above 64K. 256K is about the limit of a 6 GB card with the KV on the GPU.
- **PCIe slots:** a GPU plus 3 boards needs 4, two GPUs plus 4 boards need 6.

## What the FPGAs are good for

**With today's bitstream they do not make a single chat much faster** (a [new core](#new-fpga-core-the-whole-model-on-the-boards) is in work). The boards compute only the experts, about 5-9 ms of a 30-37 ms token, and take turns with
the GPU in every layer. Even with experts in no time, an RTX 2060 is
estimated to stop at 36-42 tok/s. With two GPUs, more than
one board is estimated to add nothing.

**Better: let them work on their own.** `dual --strata` starts two independent servers, one on the GPUs and one on the boards. Use the GPUs for your
chat and the boards for a second request, such as a background agent.

| Estimate, new chats | GPU server (UD-IQ3_XXS, Strata) | Board server (AitherZeal) | Both together, at most |
|---|---:|---:|---:|
| **RTX 2060 + GTX 1660, 1 board** | 55-79 | 20-21 (measured without a GPU) | 75-100 |
| 2 boards | 55-79 | 26-30 | 81-109 |
| 3 boards | 55-79 | 33-38 | 88-117 |

- Code: 69-98 on the GPUs, the same on the boards.
- The sum counts two requests at the same time, not one chat. There is no estimate for 4 boards.
- Both servers share the CPU and RAM. How much that costs is unknown, so the sums are upper limits; `bench --with` measures it.
- AitherZeal gives weaker answers than UD-IQ3_XXS ([comparison](docs/faq.md#is-this-a-1-bit-model-how-good-is-it)).
- About 43 GiB of RAM keeps everything in memory.

**A faster GPU instead?** Others report [155-314 tok/s](https://github.com/feveromo/qwen4-3090) on a used RTX 3090, depending on engine and text; asking price around
925 EUR in December 2026.

**Muse Glimmer 1.5 30B** is where the boards help most: it has no experts and does not fit the GPUs, so the boards replace slow CPU memory.
Estimate for RTX 2060 + GTX 1660: 3-5 tok/s without boards, 5 with one, 9 with four ([details](docs/muse.md)).

The estimates for the boards with today's bitstream were re-checked independently; all are model arithmetic.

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

Everybody uses `http://192.168.1.10:8080/v1` with their own key in any app that speaks the OpenAI API.

- **Equal shares:** every user gets one step in turn. While someone sends a long text, the others keep about half of their speed instead of
  nearly stopping (simulated: 55 % instead of 12 %).
- **More requests do not mean more speed:** one request per person runs, a second one only while a place stays free. When more than N people
  write, the one who has waited longest since their last turn is next.
- **The speed is shared, not multiplied.** Two users together should get a bit more than one alone; how much has not been measured.
  `scripts/bantam.sh bench --users 4` shows it (on a server without keys, or with `BENCH_KEYS=key1,key2,...`).
- **Context:** `--ctx` is per person here, default 16384. More users or more context leave less room for the expert cache.
- **No encryption:** trusted LAN only, or behind a VPN or an HTTPS proxy. Without keys it listens on this machine only.

After an update run `scripts/bantam.sh build-fast` once more: the equal split is a patch in that engine.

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

The model has 10,240 small "expert" networks and uses 8 per layer for each token. The GPU computes everything else. The experts are cached
on the GPUs, with the rest in RAM, or sit in the FPGAs' own memory.
With `dual`, the boards run a second model of their own, together with the CPU.

What this fork adds to [TritFabric](https://github.com/flufy3d/TritFabric):

- **GPU support** through [Bantam](https://github.com/BenediktChlopik/bantam), an unpatched submodule, so updates merge cleanly.
- **3-bit models on the FPGAs** without a new bitstream: all 40 layers of UD-IQ3_XXS. The weights change a little on the way: IQ3_XXS by ~1.9 %, IQ4_XS
  (layers 24-39) more ([numbers](docs/bantam.md#ud-iq3_xxs-and-other-ordinary-quants)).
- **Several boards and several GPUs** for one model, with automatic planning.
- **Strata for RTX 20 and GTX 16** (`strata`): two unequal cards, 256K window, a small word table for drafts, and tuning of the switches that Strata has never been measured
  with on these cards.
- **Linux** instead of Windows, using the kernel's VFIO.
- **Several users at once** (`serve`): equal shares of the speed and a key per person ([how](#several-users)).
- **Two servers side by side** (`dual`), so that GPUs and boards do not wait for each other.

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
| Two users at once, two GPUs, newer engine | 16 of 16 for both |
| Two users at once, two GPUs, Bantam's engine | 7, then a near tie |
| `serve` against a stand-in server | keys, turns, closed paths and hang-ups work |
| Muse Glimmer (5 layers), two GPUs + 2 or 4 boards | 16 of 16 |
| `dual` and `bench --with` against stand-in servers | start, CPU split, stop and measurement work |
| `strata` against a stand-in server | right settings for every choice of cards; `tune` keeps the fastest, `check` finds changed answers |
| Strata itself | compiles for these cards; not run: no GPU here |

Not tested: CUDA, real boards, accepted `--mtp` guesses, a real network.

The script tests need no model, GPU or board:

```bash
python3 tests/bantam/tune_check.py
python3 tests/bantam/users_check.py
python3 tests/bantam/bench_check.py
python3 tests/bantam/spec_matrix_check.py
python3 tests/bantam/cache_sim_check.py
python3 tests/bantam/dual_check.py
python3 tests/bantam/strata_check.py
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

All gains are estimates from models; nothing has run on a real GPU or board yet. Gains do not simply add up. Rows that do not name prose or
code count the same for both.

**Possible tok/s upgrades**

| Upgrade | Setup | tok/s now -> possible | State |
|---|---|---|---|
| **Strata instead of llama.cpp** | two GPUs, prose / code | 37-47 / 41-47 -> 55-79 / 69-98 | built, needs a run on your PC |
| **Strata's speed switches on RTX 20 / GTX 16** (`strata tune`) | two GPUs | not estimated; a similar set brought others +14 % on a Tesla P100 | built, needs your PC |
| **The board as a second server** (`dual --strata`) | two GPUs + 1 board | +20 for a second request, 0 for the first | built, needs your PC |
| [New core](#new-fpga-core-the-whole-model-on-the-boards): the whole model on the boards | 4 boards + RTX 2060 for guesses, prose / code | 45-57 / 82-101: hardly more than Strata without boards | in work |
| New core + both GPUs compute the most used experts | 3 boards, prose / code | 55-79 / 69-98 -> 46-60 / 93-121 | the boards' side is simulated, no GPU program yet |
| the same | 4 boards, prose / code | 55-79 / 69-98 -> 56-73 / 112-146 | the same |
| Newer llama.cpp + all ten kernel fusions | RTX 2060, boards with free experts | 36-42 -> at best 39-53 | idea; slower than Strata |
| CPU computes a share of the rows (Muse) | 1 board | 3.2-3.6 -> 4.9-5.0 | built, simulated |
| the same | 2 boards | 5.5-5.6 -> 6.7-6.8 | built, simulated |
| the same | 4 boards | 8.4-8.5 -> 9.1-9.3 | built, simulated |
| More of `down` on the CPU (UD-IQ3), CPU at 30 GB/s | 3 / 4 boards | 26-29 -> 29-33 / 25-27 -> 30-33 | built, on by itself if RAM is free |
| Better bitstream, same job (experts only) | one GPU / two GPUs | +10-12 % / 0-2 % | not worth it |

**Measure first**

- [ ] CPU speed on Q4_K rows: `scripts/bantam.sh cpu-speed` (10.8 GB/s per thread on the test machine, 4.8 before the faster kernel), and the handoff time. **Gain:** none by itself; decides how much the CPU can take over.
- [ ] GPUs alone on real hardware (`strata run`, `strata tune`, then `bench --runs 3 --json`; for large windows `bench --fill 200000`). **Gain:** none by itself; replaces the estimates.
- [ ] One real board, then several; check the UD-IQ3 four-experts layout (simulated only). **Gain:** none by itself; without it no board number is real.
- [ ] DFlash2 / speculative decoding with and without boards: acceptance rate and tok/s. **Gain:** not estimated.
- [ ] Slowdown of the two `dual` servers on each other (`bench --with`). **Gain:** none by itself; shows how much of the `dual` sum is left.

**Fewer GPU kernel launches** (about 2,500 per token, [details](docs/gpu-launches.md))

- [ ] Faster quantized matrix-vector kernels: about 70 % of the measured GPU time. **Gain:** not estimated; probably the largest GPU item.
- [ ] Fuse small kernels. All ten candidates. **Gain:** RTX 2060 36-42 → at best 39-53 tok/s (3 boards with UD-IQ3: 26-29 → 28-34).
- [x] `tune` now tries the lookup on the host too. Still to measure: whether the newer engine's in-graph expert cache costs more launches than it saves. **Gain:** up to 0.7-1.6 ms per token (about +1-3 tok/s), if the cache turns out to cost that much.

**Speculative decoding with boards**

- [ ] Load board layers at start, not at their first cache miss. **Gain:** first tokens only, no steady tok/s.
- [x] Keep draft steps short, so the boards are not left idle: `tune` now tries repeated-text drafts of at most 7 tokens. **Gain:** not estimated.

**Expert cache**

- [ ] Record router traces of the real model and compare cache policies (`scripts/cache_sim.py`). **Gain:** not estimated in tok/s; on synthetic traces an ideal policy had 42-50 % fewer misses (Bantam: at most 35 % better).

**Boards**

- [x] Muse: the CPU's speed is measured at the start and sets its share. **Gain (estimate):** 1 board 3.2-3.6 → 4.9-5.0, 2: 5.5-5.6 → 6.7-6.8, 4: 8.4-8.5 → 9.1-9.3 tok/s at 15 GB/s; 6.2 / 7.7 / 9.8 at 30 GB/s.
- [x] UD-IQ3: more of `down` on the CPU, on by itself when the CPU is fast enough and RAM is free ([how](docs/bantam.md#ud-iq3_xxs-and-other-ordinary-quants)). **Gain (estimate):** 3 boards 26-29 → 29-33, 4 boards 25-27 → 30-33 tok/s at 30 GB/s; nothing with 3 boards at 10 GB/s.
- [x] Faster CPU kernel, threads that stay awake between layers. **Measured** (boards simulated, 2 cores): our CPU work per token fell to less than half ([table](docs/bantam.md#the-hosts-part-of-the-time)). **Gain:** in tok/s only where the CPU was slower than the boards: 1-2 boards, and Muse.
- [ ] A better bitstream for the same job (experts only) is not worth it ([why](docs/bitstream-decision.md)). **Gain:** about +12-14 % for Muse, +9-17 % for UD-IQ3 with 3-4 boards, for weeks of work.

### New FPGA core: the whole model on the boards

Today the boards compute only the experts, 0.22 of the 2.3 GB of weights that a token reads. The new core computes everything on the boards and checks 8
guessed tokens for every pass over the weights, because DDR4 is the limit and not the arithmetic. The RTX 2060 guesses (DFlash2). It is built from
scratch, next to today's bitstream, which stays.

**It is made for 3-bit files:** it computes the matrices of UD-IQ3_XXS exactly as they are in the file, in all six formats. Only the small router is rounded to
8 bits.

| Estimate (tok/s), UD-IQ3_XXS, 16K window | Prose | Code | Math |
|---|---:|---:|---:|
| 4 boards, RTX 2060 only guesses | 45-57 | 82-101 | 121-150 |
| the same, everything but the experts at 4 bits (slightly weaker answers) | 54-69 | 93-117 | 138-173 |
| **4 boards, both GPUs also compute the most used experts** † | 56-73 | 112-146 | 166-217 |
| 3 boards, the same † | 46-60 | 93-121 | 138-179 |
| 2 boards, the same † | 35-44 | 71-90 | 105-134 |

- **Simulated, not measured:** on 4 boards a step of 8 tokens takes 17.6 ms for the experts and 13.6 ms for the rest of the 40 layers, from a simulation of the real
  design at 200 MHz. DDR4 is busy about 95 % of the time there. Calculated: output matrix and sparse attention. Assumed: 3-5 ms on the GPU for guessing.
- **Text matters:** of 8 tokens per step 1.8 are right for prose, 3.9 for code, 5.8 for math (measured by others).
- **†** The boards are ready for it in simulation; the GPU program does not exist, and its speed is an assumption. 2 or 3 boards **need** the GPUs' memory, because
  the file does not fit on them alone. 4 boards hold it with a 128K window, not with 256K.
- **Compare with software:** Strata on the two GPUs alone is estimated at 55-79 tok/s for prose and 69-98 for code. So the new core pays off only with 3 or 4 boards, and
  only for code and math. With one board it does not.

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
