# ⚡ bun-engine

![bun-engine: one API, one pool per model, optional FPGA boards](docs/media/repo-banner.png)

**Qwen4-35B and Muse Glimmer 30B on one consumer graphics card.** Old Microsoft FPGA boards are an optional extra.

**Main models:** [Qwen4-35B-A3B as UD-IQ3_XXS (3-bit) and Muse Glimmer 30B with ternary weights](docs/decisions/0008-three-bit-first.md).

Set up for one PC ([issue #5](https://github.com/BenediktChlopik/bun-engine/issues/5)): **NixOS 25.05, Ryzen 7 5800X, 16 GB RAM, GTX 1660 6 GB
(sometimes an RTX 2060), no FPGA board**. An RTX 3060 and up to four FPGA 1768 boards work as well ([their speeds](#speed-estimates-with-a-256k-window-toks)).

> **What to expect on a GTX 1660** (Qwen4 UD-IQ3_XXS, 256K window, [measured by a user](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) with 31 GiB of RAM):
>
> | Engine | Output: writes | Input: reads a new prompt |
> |---|---:|---:|
> | Strata, our build, tuned | about 33 tok/s (28 right after the long prompt) | **154 tok/s** (16,000 tokens in about 1:45 minutes) |
> | RustingStrata 1.9.0 | 28-32 tok/s | 343-366 tok/s, but [perhaps partly from the cache](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) |
>
> When a chat goes on, only the new part is read.
>
> ⚠️ We ourselves have tested only without a graphics card. **That user's two PCs are planned with 16 GB of RAM each since 29 December** (the server with this GTX 1660 and a laptop with an RTX 2060), and the
> table above was measured with 31 GiB. With 16 GB about 12 GiB of the model have to stay in RAM beside the card, which is more than is free: expect less. Measured with 16 GB so far: only the RTX 2060,
> [36 tok/s writing and 275 to 416 reading](#rtx-2060-measured). [What holds a 16 GB PC down, in order](#bottlenecks).

## 🧩 Pick your setup

<details>
<summary><b>Which guide for which hardware</b></summary>

- **Qwen4 on a GTX 1660, RTX 2060 or RTX 3060:** `rusting build`, then `start qwen`, later `rusting tune`: [RustingStrata](#rustingstrata-the-third-engine), the standard engine
- **Another engine:** `--llama` puts Qwen4 and Muse on llama.cpp, `--engine strata` puts Qwen4 on Strata ([all differences](#which-engine-start-takes))
- **RTX 2060 (6 GB):** [its own guide](#with-the-rtx-2060)
- **One RTX 3060 alone (12 GB):** Muse 3 bit fits the card whole: `download muse-iq3`, then `start muse --llama` ([guide](docs/muse.md#one-rtx-3060-alone)). Qwen4: `strata build`, `strata tune --own` ([fork kernels](#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060)). One model at a time; nothing measured here
- **A gaming PC with an RTX 3060 beside this one:** its card joins while nobody plays, `start share` there and `pool remote` here ([how](#the-gaming-pc-helps-while-nobody-plays))
- **Both models on one card, one at a time:** [the pool](#-several-models-the-pool), `bun-engine pool switch NAME`
- **Coding in one project:** `strata run --lookup /your/project`, after `strata lookup build` ([what it gains](docs/lookup.md))
- **Share with friends:** `serve --users 4` (with `--muse` for Muse)
- **Pictures in the chat (Qwen4):** `download vision`, then `start rusting`: [how, and other add-ons](#rusting-vision) (untested with the real file)
- **Search in your own files:** `download embed`, then `embed`: [embeddings](#embeddings-for-search-in-your-own-files) on the CPU,
  port 8081 (untested with the real model)
- **Long chats in a small window:** `start diet` in front of a running model finds the passages that fit the question; `start rusting --endless` lets a chat outgrow its window:
  [chats without an end](#chats-without-an-end) (tried with stand-ins only)
- **Text to speech:** `speak setup`, `download neutts`, then `speak`: [speech](#speech-text-to-speech) on the CPU, port 8082
  (untested with the real model)
- **Muse Glimmer 30B:** `download muse`, then `start muse`, or `start muse --llama` (one RTX 3060: [the 3-bit file](docs/muse.md#one-rtx-3060-alone))
- **Coding adapter (LoRA):** `lora` ([how](docs/lora.md)) with a ready-made [DeepSeek-distilled adapter](#7a-nvidia-gpus-with-strata-recommended-for-gpus)
  or your own; untested, never run on a GPU

**The four engines:**

| Engine | Server names | Runs | On |
|---|---|---|---|
| 1. [RustingStrata](#rustingstrata-the-third-engine), the standard | `qwen`, `muse`, `rusting` | Qwen4, Muse | NVIDIA, [boards as helpers](#rusting-boards) |
| 2. llama.cpp | `qwen --llama`, `muse --llama`, `bantam`, `cluster`, `ternary` | Qwen4, Muse, other GGUF files | NVIDIA, CPU, boards |
| 3. Strata | `qwen --engine strata` | Qwen4, Muse | NVIDIA |
| 4. [`fpga`](#fpga-the-fourth-engine), our own in C++ | `fpga` | ternary AitherZeal | FPGA boards, or the CPU alone |

With more hardware than the target PC:

- **A second GPU:** Qwen4 and Muse at once, `pool up configs/pools-rtx3060.json` ([how](docs/muse.md#with-an-rtx-3060-12-gb))
- **An FPGA board:** a second model on it, `board pack`, then `dual --strata` (needs more RAM)

All run as `bin/bun-engine <command>`. [Full options](#which-setup-fits)

</details>

## 🏁 Start

<details open>
<summary><b>Install and first commands</b></summary>

x86-64 Linux, NVIDIA driver 580+, **16 GB RAM**, SSD. Target PC: NixOS, Ryzen 7 5800X, one GTX 1660 6 GB.

On NixOS first read [the NixOS steps](#nixos) and run everything inside `nix-shell`.

16 GB is tight for Qwen4: it reads part of its weights from the SSD again and again, is slower (not measured) and may
not load at all. 24 GB or more avoids most of that.

**Disk:** Qwen4 (~28 GB) and one Muse file (~11 GB) are ~39 GB. Qwen4 on Strata as well needs ~20 GB more: with ~60 GB free that leaves no room for
CUDA and the builds.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
bin/bun-engine download UD-IQ3_XXS      # ~28 GB
bin/bun-engine rusting build            # the engine; needs Rust 1.95 and the CUDA toolkit (NixOS: in nix-shell shell-rusting.nix)
bin/bun-engine download muse            # 11.7 GB
bin/bun-engine pool mode bundled        # Qwen4 and Muse in one pool, one of them loaded
bin/bun-engine start pool               # http://127.0.0.1:8000/v1, "model": "qwen"
bin/bun-engine pool switch muse         # changes over; back: pool switch qwen
```

[Step by step, with checks](#pool-qwen-muse). Only Qwen4: leave out the last four lines and run `bin/bun-engine start qwen` (http://127.0.0.1:8080/v1). On llama.cpp instead (first `bin/bun-engine build`): `start qwen --llama`, `start pool --llama`. Muse is untested with the real file.

One RTX 3060 alone, for the most tok/s: 3 bit plus a small draft model ([details](docs/muse.md#--fast-drafting-with-a-small-model);
untested with our build):

```bash
bin/bun-engine build
bin/bun-engine download muse-fast       # 13.5 GB
CARDS=0 bin/bun-engine muse --fast --ctx 16384
```

**Measure your PC** (nothing is measured on the target PC yet): after the download, this starts one setting after another and writes one report to send back
([what it runs](#muse-ternary-on-one-rtx-3060-12-gb-the-main-path-for-muse)). Stop a running server first.

```bash
CARDS=0 bin/bun-engine measure muse       # report: runs/measure/muse.md
bin/bun-engine measure qwen               # after "strata setup"
```

Pure ternary instead:

```bash
bin/bun-engine download muse-ternary      # 8.8 GB
MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf CARDS=0 bin/bun-engine muse --ctx 16384
```

**In the background, with short commands:** `bin/bun-engine` starts the same servers, waits until they answer and keeps them running after the
terminal closes ([command line guide](#-dashboard-and-command-line)). Tried with stand-in servers and a tiny model on the
CPU, not on a card.

```bash
export PATH="$PWD/bin:$PATH"          # once per shell, in this folder
bun-engine start muse --ctx 16384     # or: start qwen, start embed, start speak
bun-engine status                     # what runs, and where
bun-engine hardware                   # what on this PC slows it down
bun-engine stop
bun-engine web                        # the same as a web page: the dashboard, below
```

</details>

## 🔧 Installation

<details>
<summary><b>Install guide: Linux, step by step (also for AI agents)</b></summary>

Audience: an AI agent (or a script) that must install bun-engine end to end on a Linux machine.
Linux only. Every step has a **check** that must pass before you continue. Do not skip checks, do not improvise
around a failed check: report it.

**This PC's main path is [Qwen4 on a GTX 1660](#1-qwen4-on-a-gtx-1660-16-gb-ram-256k-window)** (sometimes an RTX 2060). Start there.

On **NixOS** read [NixOS](#nixos) first: the packages come from `shell.nix`, not from `apt-get`.

### 1. Qwen4 on a GTX 1660 (16 GB RAM, 256K window)

The main path: a GTX 1660 (6 GB, no tensor cores), with Qwen4 first and then [a pool with Qwen4 and Muse](#pool-qwen-muse). With an RTX 2060 in the PC too, or instead, see [With the RTX 2060](#with-the-rtx-2060).
Self-contained: follow this section and the ground rules in [section 0](#0-ground-rules-for-the-agent). Needs no FPGA board, but Rust 1.95 and the CUDA toolkit.
[`bin/bun-engine`](#bun-engine-start-stop-status-and-a-web-page) is the one command line: it downloads, sets up and runs the servers.

**What was tested:** a user, gredo11dev, ran both engines on a GTX 1660 with 31 GiB of RAM: RustingStrata 1.9.0 (28-32 tok/s) and Strata with chats of up to 168,000 tokens
([33 tok/s](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)). **Not tested:** RustingStrata 1.9.1 with our patches on any card, 16 GB of RAM, NixOS with a card. We ourselves tested only with stand-ins for the cards.

| Item | Need | Check |
|---|---|---|
| GPU | GTX 1660 (6 GB). RustingStrata and Strata run on it ([user report](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)) | `nvidia-smi` lists it |
| Driver | 580 or newer | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` |
| RAM | 16 GB is enough: what does not fit in it is read from the SSD (offloading), slower | `free -g` |
| Disk | SSD with about 50 GB free; with Muse 12 GB more, and room for the CUDA toolkit and the build | `df -h .` |
| For RustingStrata | Rust 1.95 or newer and the CUDA toolkit (NixOS: `nix-shell shell-rusting.nix`) | `cargo --version`, `nvcc --version` |
| For llama.cpp | CUDA toolkit 12.x, clang, cmake, ninja ([packages](#1b-requirements); NixOS: `nix-shell`) | `nvcc --version` |
| Tools | git, aria2, Python 3.10 or newer with venv | `python3 -c 'import venv, ensurepip'` prints nothing |

**The 256K window on 16 GB works by offloading.** The experts (about 14 GB) stay in the model file; Linux keeps as many of them in RAM as are free
and reads the rest from the SSD, with nothing to set ([how the RAM is used](#less-ram)). The older part of the window is in RAM as well and grows
with the chat, up to 3.4 GB at 256K. That is slower than with everything in RAM; how much is **not measured**. Setup warns that the model may not
load or may be very slow: go on, and report what happens. Close other programs first. Below 24 GB of RAM
RustingStrata keeps the window in 4 bits by itself; with Strata add `--kv q4_0` (answers change a little).

Ask the human before `download` (about 28 GB) and `download muse` (11.7 GB). On NixOS first do [the NixOS steps](#nixos).

**Model files already on the disk?** Skip `download`. `strata setup` and `rusting` look for both parts of UD-IQ3_XXS in this repository, the current
folder, `~/models`, the caches of Hugging Face and LM Studio, `/models`, `/srv/models`, `/opt/models` and `/mnt/*/models`, and use them where they
are. For any other place set `Q4_MODELS` to the folder that holds `UD-IQ3_XXS/`, also for `start`:

```bash
Q4_MODELS=/path/to/unsloth bin/bun-engine start qwen --dry-run    # check: "command :" names /path/to/unsloth/UD-IQ3_XXS/...
```

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
bin/bun-engine download UD-IQ3_XXS
bin/bun-engine rusting build                           # several minutes. NixOS: in "nix-shell shell-rusting.nix". Check: a line starting with "built   :"
bin/bun-engine start qwen --dry-run                    # check: "card    :" says GTX 1660, "command :" names the model file
bin/bun-engine start qwen                              # check: "ready   : http://127.0.0.1:8080/v1"; the window is 256K by itself
```

**On another engine:** `start qwen --llama` (llama.cpp, after `build`), or Strata, which needs no Rust and no CUDA toolkit, but about 3 GB more on the disk:

```bash
bin/bun-engine strata setup --ctx 262144               # check: the last line starts with "ready"
bin/bun-engine start qwen --engine strata --ctx 262144 # check: "ready   : http://127.0.0.1:8080/v1"; the first start takes a few minutes
```

The engine versions this was written for, and how to go back after a bad update: [Recorded versions](#recorded-versions-29-december-2026).

Then:

```bash
bin/bun-engine status                                 # check: "qwen   ready"
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'      # check: a sensible answer
```

`bin/bun-engine logs qwen` shows the server's output, `bin/bun-engine stop qwen` ends it. Faster settings for this PC: `bin/bun-engine rusting tune --quick`; `start qwen` uses them
from then on. In Strata's log (`runs/strata/src/terminal/strata-*.log`), `experts via mmap` means that they are read from the model file:
expected here. If a step fails, report its output word for word. All options and tuning: [7a (Strata)](#7a-nvidia-gpus-with-strata-recommended-for-gpus).
Also read [the notes on a GTX 1660](#a-gtx-1660-computes-the-model).

<a id="pool-qwen-muse"></a>
#### Open a pool with Qwen4 and Muse

One address for both models. With 16 GB of RAM **one of them is loaded at a time** and gets every card; a command changes over. Do this after Qwen4 has answered above.

```bash
bin/bun-engine stop qwen                               # the pool needs the card
git submodule update --init                            # if the clone was made without the submodules
bin/bun-engine rusting build                           # the engine of both; several minutes. NixOS: in "nix-shell shell-rusting.nix". Check: "built   :"
bin/bun-engine download muse                           # 11.7 GB. Check: "checksum ok"
bin/bun-engine start muse --dry-run                    # check: "command :" names the model file, no error
bin/bun-engine pool mode bundled                       # check: "mode    : bundled", then a line for qwen and one for muse
bin/bun-engine start pool                              # check: "ready   : qwen"
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'      # check: a sensible answer
bin/bun-engine pool switch muse                        # unloads qwen, loads muse. Then the same request with "model":"muse"
bin/bun-engine pool switch qwen                        # and back
bin/bun-engine pool                                    # what there is and what is loaded
```

- **The address is port 8000**, not 8080. A request for the model that is not loaded gets HTTP 503; it does not load it.
- **Muse is slow on a 6 GB card:** on llama.cpp by our estimate 3-5 tok/s on a GTX 1660, 9-12 with an RTX 2060 beside it, at 16K. On RustingStrata nobody has measured or estimated it, and it has [limits](#rusting-muse).
  Muse has never run here with the real file.
- **Muse on llama.cpp instead** (`bin/bun-engine build` first): `bin/bun-engine pool remove muse`, then `bin/bun-engine pool add muse --llama --gpus 0 --off -- --ctx 65536` (both cards: `--gpus 0,1`).
- **Both models loaded at once** needs two cards and 24 GB of RAM or more: `bin/bun-engine pool mode per-card`. On 16 GB expect swapping or a failed start.
- **In the pool both run on RustingStrata,** Qwen4 with the settings of `rusting tune` if you have run it. This time on llama.cpp: `bin/bun-engine start pool --llama`; for good, or on
  Strata: [how](#pool-engines). A pool file from before 29 December keeps its engine until you run `pool mode` again.
- `bin/bun-engine stop pool` ends it. `pool mode` replaces `runs/pools.json` and keeps the old one as `.bak`.

#### With the RTX 2060

Qwen4 UD-IQ3_XXS with the 256K window on an RTX 2060 with 6 GB. **Never run on this card:** 43-62 tok/s with Strata is an
[estimate](#speed-summary-current-estimates). For RustingStrata one user reports 45-50 tok/s writing and 540-855 reading, with a larger file, a 128K
window in 4 bits and 31 GB of RAM ([what others found](#faster-on-a-gtx-1660-or-rtx-2060-what-others-found)). Requirements are those of the table above (driver 580 or newer,
16 GB of RAM, about 50 GB free on the SSD). The model files are the same as for the GTX 1660.

**1. The card's number.** With both cards in the PC, note the number of the RTX 2060; below it is `0`. Alone it is always `0`.

```bash
nvidia-smi -L                                          # check: "GPU 0: NVIDIA GeForce RTX 2060"
```

**2. With RustingStrata,** the standard (needs Rust 1.95 and the CUDA toolkit, on NixOS `nix-shell shell-rusting.nix`):

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
bin/bun-engine download UD-IQ3_XXS                     # about 28 GB, ask first; skip it if the files are there
bin/bun-engine rusting build                           # check: a line starting with "built   :"
bin/bun-engine start qwen --main 0                     # check: "card    : 0 (NVIDIA GeForce RTX 2060)" and "ready"
bin/bun-engine stop qwen                               # the tuning needs the card for itself
bin/bun-engine rusting tune --quick --main 0           # check: "best    :" and "goal    :"
bin/bun-engine rusting check
bin/bun-engine start qwen                              # the tuned settings remember the card
```

**3. Or with Strata** (needs neither Rust nor the CUDA toolkit):

```bash
bin/bun-engine strata setup --main 0 --dry-run         # check: "--gpu 0"
bin/bun-engine strata setup --main 0                   # check: the last line starts with "ready"
bin/bun-engine start qwen --engine strata --main 0 --helpers none      # check: "ready   : http://127.0.0.1:8080/v1"
bin/bun-engine stop qwen                               # the tuning needs the card for itself
bin/bun-engine strata tune --quick --main 0 --helpers none    # check: "best    :" and "goal    :"
bin/bun-engine strata check                            # check: "same answers"
bin/bun-engine start qwen --engine strata              # now with the tuned settings
```

- **Both cards in the PC:** without `--helpers none` Strata computes on the RTX 2060 and the GTX 1660 holds experts; that is the faster way by the
  estimate (55-79 tok/s). RustingStrata is started on one card here and takes the GTX 1660 by itself, so `--main` is needed for the RTX 2060.
- **To stay on the GTX 1660 alone:** its number with `--main N` in `strata setup`, and `--main N --helpers none` in `start qwen --engine strata`.
- **Settings for 6 GB come by themselves:** Strata keeps 8,192 tokens of the window on the card, RustingStrata keeps the window in RAM and
  lets a prompt borrow the experts' room ([what is set](patches/rustingstrata/README.md)).
- **An RTX 2060 with 12 GB** counts as a larger card: Strata then keeps 32,768 tokens there, and RustingStrata decides by itself.
- **It does not start?** Close programs that use the card (`nvidia-smi` lists them), then try `--kv q4_0` with Strata; with RustingStrata first
  `--plain`, then `--kv q4`. Another `--kv` changes answers a little. Report the error word for word.

#### Switches to try on the GTX 1660

Two changes of ours to Strata were meant for cards like this one. A user has tried both with `bin/bun-engine strata build` and `bin/bun-engine strata tune --own`
([every row](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)): DraftBridge (`STRATA_DRAFTBRIDGE=1`, longer drafts from the text of the chat) was as fast as without it (31.8 against 31.7 tok/s), and
prompt attention in fp16 (`STRATA_PA_F16=1`) read no faster (152 against 153).

**Reading prompts faster is the open problem.** A new prompt of 16,000 tokens was read at 154 tok/s on a user's GTX 1660; the goal is 300. With 8,192 tokens of
the window on the card (the default on 8 GB or less) the short prompt of `tune` was read at 368 tok/s, but [not a long one](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december). To search on:

```bash
bin/bun-engine strata build            # once, takes long; check: the line starting with "built   :"
bin/bun-engine strata tune --prompt    # up to an hour; check: the line starting with "goal    :" says reached or NOT reached
bin/bun-engine strata check            # are the answers still the same? Some of these settings round differently
```

Then `bin/bun-engine start qwen --engine strata` uses what it found. Run a plain `strata tune` before it, not after: that one starts over. Nobody has run `tune --prompt` on a card yet.

For long prompts try [RustingStrata, the third engine](#rustingstrata-the-third-engine): on the same GTX 1660 it read a prompt of 22.5K tokens at 366 tok/s with 7.7 GiB of RAM. The user
is no longer sure that this prompt was new to the engine, so it should be measured again.

#### Each card alone at 256K: tune and measure

For issues [#14](https://github.com/BenediktChlopik/bun-engine/issues/14) (RTX 2060) and [#16](https://github.com/BenediktChlopik/bun-engine/issues/16)
(GTX 1660). `nvidia-smi -L` gives the card numbers; below, with both cards in the PC, the RTX 2060 is `0` and the GTX 1660 is `1` (a card that is
alone is `0`). Stop a running server first (`bin/bun-engine stop qwen`). Finish one card
before the next: `tune` overwrites `runs/strata/start-tuned.sh`, and `measure` starts with it.

```bash
# GTX 1660 (issue #16), the card this PC mostly has
bin/bun-engine strata tune --main 1 --helpers none         # an hour or more; check: the last lines start with "best" and "start it"
bin/bun-engine strata check                                # check: "same answers" or "nothing to check"
MEASURE_DIR=runs/measure/1660 bin/bun-engine measure qwen --fill 245000 -- --main 1 --helpers none

# RTX 2060 (issue #14): the same with its number
bin/bun-engine strata tune --main 0 --helpers none
bin/bun-engine strata check
MEASURE_DIR=runs/measure/2060 bin/bun-engine measure qwen --fill 245000 -- --main 0 --helpers none
```

Send back `runs/measure/2060/qwen.md` and `runs/measure/1660/qwen.md`. Each has the speed in a new chat and behind 245,000 tokens, the most RAM
and swap in use, and the same with `--kv q4_0` beside the answers of both, to judge what the smaller window format changes.

**The window on a 6 GB card.** 8,192 of its tokens stay on the card, as in Strata's own setup; the rest is in RAM. Until 27 December our launcher kept
32,768 there, which took the room of about 250 experts. A user's GTX 1660 wrote fastest with 8,192
([#31](https://github.com/BenediktChlopik/bun-engine/issues/31), [#39](https://github.com/BenediktChlopik/bun-engine/issues/39)). `tune` still tries 16,384 and 4,096 behind the long prompt and counts reading and writing
together. If 8,192 does not start, it goes on with 4,096.

---

**For every other setup, install this way:**

| Want | Do |
|---|---|
| Qwen4-35B-A3B UD-IQ3_XXS on a GTX 1660 (main path) | [section 1](#1-qwen4-on-a-gtx-1660-16-gb-ram-256k-window) |
| Qwen4 and Muse in one pool | section 1, then [the pool](#pool-qwen-muse) |
| Qwen4 on other NVIDIA GPUs | sections 0, 1b, 2, then [7a (Strata)](#7a-nvidia-gpus-with-strata-recommended-for-gpus). Skip 3-6 |
| One RTX 3060 12 GB alone | [section 1a](#1a-one-rtx-3060-alone-12-gb) |
| Both models with an RTX 3060 12 GB (not this PC's card any more) | sections 0, 1b, 2, then [RTX 3060](#rtx-3060-12-gb-qwen4-and-muse) |
| Muse Glimmer 30B (ternary) | sections 0, 1b, 2, then [Muse, ternary](#muse-ternary) |
| Ternary AitherZeal (secondary) | sections 3-6 |
| Any other ternary GGUF from Hugging Face | sections 0, 1b, 2, then `bin/bun-engine ternary` ([docs/ternary.md](docs/ternary.md)). Ask before downloading |

#### Model download pages

The commands below fetch the files from these Hugging Face pages. Read a model's license and usage policy on its page.

| Model | Page | Command |
|---|---|---|
| Qwen4-35B-A3B UD-IQ3_XXS (~28 GB) and its `--dflash` draft model | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `download UD-IQ3_XXS`, `download dflash2` |
| Muse Glimmer ternary hybrid (11.7 GB, default) | [HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF](https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF) | `download muse` |
| Muse Glimmer pure ternary (8.8 GB) | [HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF](https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF) | `download muse-ternary` |
| Muse Glimmer IQ3_XXS, 3 bit (11.1 GB), for one 12 GB card | [AtomicChat/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF) | `download muse-iq3` |
| Muse Glimmer for `--fast` on one 12 GB card: 3 bit (12.6 GB) and a small draft model (0.9 GB) | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF), [ARRANCORE](https://huggingface.co/ARRANCORE/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM) | `download muse-fast` |
| Qwen4's image reader (614 MB) | [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | `download vision`, for [pictures](#rusting-vision) |
| two loop adapters for Qwen4 (47 MB, MIT) | [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) | `download loops`, for [`--loops`](#rusting-loops) |
| Muse Glimmer Q4_K (15.7 GB) and its draft model | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | `download muse-q4k`, `download muse-dflash` |
| AitherZeal, ternary Qwen4 (23.5 GB) | [Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE](https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE) | `hf download`, section 4 |

#### Muse, ternary

Ask before downloading (11.7 GB). GPUs and CPU; the boards cannot take this file, so keep `CARDS=0`. Untested with the real file.

```bash
git submodule update --init
bin/bun-engine build                             # needs the CUDA toolkit
bin/bun-engine download muse                          # ternary hybrid
CARDS=0 bin/bun-engine start muse --llama --dry-run           # check: a plan, no error
CARDS=0 bin/bun-engine start muse --llama --ctx 16384         # check: "ready   : http://127.0.0.1:8080/v1"
```
Quality and the other files: [docs/muse.md](docs/muse.md#the-model-files).

---

Sections 3-6 are about the ternary model (7 and later cover both kinds): the `third_party/tritfabric/host/` engine runs ONE model, `AitherZeal-35B-v2-PTQ1_0-MoTE` (Qwen4-35B-A3B ternary, GGUF, 23.5 GB). Other models and
other quantisations do not load in it. That engine runs host-only (CPU) or with Microsoft FPGA 1768 boards (PCI `1172:E003`)
and optionally an NVIDIA GPU. **For the ternary path, host-only is the baseline: get it working first.**

Status of this port: built and unit-tested on Ubuntu 24.04 + clang 18 without the model and without any card. The VFIO
transport, the CUDA backend and all tok/s numbers are NOT verified on real hardware. Say so in your report.

### 1a. One RTX 3060 alone (12 GB)

For a PC whose only card is an RTX 3060 12 GB (not this PC's usual card). Follow this section and the ground rules in
[section 0](#0-ground-rules-for-the-agent). One model runs at a time: both listen on port 8080, and together they do not fit the card.
**Nothing here has run on an RTX 3060 with this repository**, so there is no measured speed of ours.

| Item | Qwen4 (here on Strata; standard: RustingStrata, `rusting build`, then `start qwen`) | Muse Glimmer 30B (here on llama.cpp: it fits the card whole) |
|---|---|---|
| Driver | 580 or newer | current NVIDIA driver |
| CUDA toolkit | not needed for the ready-made engine | needed to build (on NixOS: `nix-shell`, [NixOS](#nixos)) |
| RAM | 16 GB works, what does not fit is read from the SSD | the 3-bit file fits the card whole |
| Disk | about 50 GB free on an SSD | about 12 GB free |
| Speed | 54-77 tok/s, 67-96 for code (estimate) | 21 tok/s without drafting ([measured by others](docs/muse.md#one-rtx-3060-alone)) |

Get the source once: `git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine`. With more than one card in
the PC, find the 3060's number with `nvidia-smi -L` (`N` below).

**Qwen4.** Ask the human before `download` (about 28 GB) and `setup` (about 3 GB more).

```bash
bin/bun-engine download UD-IQ3_XXS
bin/bun-engine strata setup --ctx 262144               # check: the last line starts with "ready"
bin/bun-engine start qwen --engine strata --ctx 262144 --dry-run       # check: "cards" says the RTX 3060 computes
bin/bun-engine start qwen --engine strata --ctx 262144                 # check: "ready   : http://127.0.0.1:8080/v1"
```

With more cards add `--main N` to `setup`, and `--main N --helpers none` to `start`.

**Muse, 3 bit.** Ask the human before the download (11.1 GB). Keep other programs off the card.

```bash
bin/bun-engine build                                   # check: no error at the end
bin/bun-engine download muse-iq3                       # check: "checksum ok"
export MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf
CARDS=0 bin/bun-engine start muse --llama --ctx 16384 --dry-run   # check: "CPU     : feed-forward weights of 0 layers"
CARDS=0 bin/bun-engine start muse --llama --ctx 16384             # check: "ready   : http://127.0.0.1:8080/v1"
```

With more cards put `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N` in front. Change models with `bin/bun-engine stop`, then `start` the
other one.

**Optional, after it runs:** more Muse tok/s with a [small draft model](#rtx-3060-12-gb-qwen4-and-muse), and
[faster Qwen4 kernels and a second Muse engine](#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060).

### 0. Ground rules for the agent

- Ask the human before: installing system packages with `sudo`, changing kernel command line / BIOS settings, binding
  PCI devices to `vfio-pci`, downloading the 23.5 GB model, opening network ports, creating a systemd service.
- Never program, flash or reset the FPGA board (the scripts never do). Never write the user's secrets (API keys,
  HF tokens) into files in the repo or into your replies.
- Verify downloads with the SHA-256 given below; never disable TLS verification.
- Work in a clone of this repository; all paths below are relative to the repo root (`$ROOT`).
- Start, stop and watch the Muse, Qwen4, embeddings, speech and pool servers with [`bin/bun-engine`](#bun-engine-start-stop-status-and-a-web-page). Both Muse and
  Qwen4 use port 8080: `bin/bun-engine stop` one before the other.

### 1b. Requirements

| Item | Need | Check |
|---|---|---|
| OS | Linux x86-64, glibc (tested: Ubuntu 24.04) | `uname -m` prints `x86_64` |
| CPU | AVX2 + FMA + F16C + BMI2 (Haswell or newer) | `grep -o -w -E 'avx2\|fma\|f16c\|bmi2' /proc/cpuinfo \| sort -u` lists all four |
| RAM | target PC: 16 GB; this host-only AitherZeal path (sections 3-6) needs 32 GB or more | `free -g` |
| Disk | 30 GB free **on an SSD** (the 13 GB PLE table is read at random; HDD is 2.5-4x slower) | `lsblk -d -o NAME,ROTA` shows `0` for the model disk |
| Compiler | **clang >= 17** (required: the numerics rely on `#pragma clang fp contract`; gcc is not supported) | `clang++ --version` |
| Build | cmake >= 3.20, ninja, git, python3 | `cmake --version; ninja --version` |
| Optional FPGA | Microsoft FPGA 1768 with `tf_shell.sof` loaded, VT-d/IOMMU on | section 6 |
| Optional GPU | NVIDIA, CUDA toolkit 12.x with `nvcc` (built for sm_75 = GTX 1660) | `nvcc --version` |

Ubuntu/Debian packages (needs sudo, ask first):

```bash
sudo apt-get update
sudo apt-get install -y clang lld cmake ninja-build git python3 python3-pip curl pciutils numactl
```

#### NixOS

For Strata and Muse on NVIDIA cards (sections 0, 1b, 2, 7a, RTX 3060). `shell.nix` was only evaluated; **nothing here has run on a NixOS machine with a card.** The FPGA
sections are not covered. Ask the human before changing the system configuration.

1. Add to `/etc/nixos/configuration.nix`, then `sudo nixos-rebuild switch` and reboot:
```nix
{ pkgs, ... }: {
  nixpkgs.config.allowUnfree = true;
  hardware.graphics.enable = true;
  services.xserver.videoDrivers = [ "nvidia" ];       # also needed without a desktop
  hardware.nvidia.open = true;                        # GTX 16, RTX 20 and newer
  programs.nix-ld.enable = true;                      # Strata's setup installs a ready-made engine
  programs.nix-ld.libraries = with pkgs; [ stdenv.cc.cc zlib ];
}
```
2. Check, then work inside the shell of this repository (it brings CUDA 12, clang++ for the FPGA plugin, cmake, ninja, git, Python and aria2):
```bash
nvidia-smi --query-gpu=name,driver_version --format=csv   # check: every card, driver 580 or newer
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
nix-shell                                                 # the first time downloads several GB for CUDA
nvcc --version                                            # check: release 12.x
```
If `git` is missing for the clone: `nix-shell -p git`. With a driver older than 580 set
`hardware.nvidia.package = config.boot.kernelPackages.nvidiaPackages.latest;` (in `{ config, pkgs, ... }:`).

Instead of the `apt-get` lines of section 1b nothing else is installed. Run every later command inside `nix-shell`.

### 2. Get the source

```bash
git clone https://github.com/BenediktChlopik/bun-engine.git
cd bun-engine
export ROOT="$PWD"
git log --oneline | head -3
```

Check: `ls "$ROOT/bin/bun-engine" "$ROOT/scripts/start_server.sh"` both exist. The engines are not in the repository, only our patches: every build
fetches the recorded version and patches it.

#### Recorded versions (29 December 2026)

| Engine | Upstream version | Commit |
|---|---|---|
| llama.cpp | main, 29 December 2026; before: b13729 `a7309679fed956cbe27856a5e013835b8c658db5` | `fb89eb95f8936e56d5ca22241a37f5cb1075dadb` |
| Strata | v0.2.44 (engine 0.1.96) | `464a7bde8c67caf98a65a971fa8bc9856720941c` |
| RustingStrata | v1.9.1 with [our patches](patches/rustingstrata/README.md), held on purpose ([why](#rustingstrata-the-third-engine)); before: v1.9.0 `5a9ed4acb884a80ab58a61ca6690895f8fae702a` | `5090dc56fc3c2c7c2618be8ec08003255ce6c7ca` |
| TritFabric (own engine and boards) | main, 16 December 2026 | `226e6ebb3290f54bfbf67be2c54cd452e4ab20bf` |
| Bantam | your fork: its launcher `run.sh` and the model download; its engine changes are llama.cpp patches 07-10, 15 and 16 | `5e0d78bb08b51de05227965706634ca16803224d` |

**llama.cpp moved on 29 December** ([#42](https://github.com/BenediktChlopik/bun-engine/issues/42)). Upstream had rewritten the CUDA kernels that seven of
our 16 patches touch, so those were carried over by hand (03, 04, 12-15) or merged anew (16). New from upstream: a table of kernel settings for each
card generation, a RAM tier between the expert cache and the model file (`--moe-cache-host-mib`), 16-bit activations (`--act-type bf16`). With
tandem.cpp's way (`LLAMA_TANDEM=1`) the RAM tier is ignored with a warning. Speed on a card: not measured.

A new release upstream changes nothing here: an engine moves only when this repository records another commit. `strata setup` takes the
ready-made engine of exactly that release, or compiles the recorded source (then it needs the CUDA toolkit and CMake).
`git ls-files -s third_party` shows what your copy records.

If an update broke something, go back:

```bash
git log --oneline -- third_party patches        # find the last commit that worked
git restore --source=THAT_COMMIT --staged --worktree -- patches third_party/llama.cpp third_party/strata third_party/rustingstrata third_party/tritfabric
bin/bun-engine build && bin/bun-engine strata setup
```

### 3. Build (host-only, always)

```bash
bin/bun-engine build-host          # fetches TritFabric, puts patches/tritfabric on it, builds into build-linux/
```

- Further words are cmake options, the same flags as upstream: `-DTRITFABRIC_ENABLE_THINLTO=ON`, `-DTRITFABRIC_PGO_GEN=ON` / `-DTRITFABRIC_PGO_USE=ON`.

Checks (no model needed; all must print PASS / PASSED):

```bash
./build-linux/test_toolchain_smoke
./build-linux/test_qsa_kernels
./build-linux/test_multicard
./build-linux/test_gpu_pool
./build-linux/test_ctx256k
./build-linux/test_weights_memory
./build-linux/fpga_gate_g4_verify --mock --skip-golden
./build-linux/test_fpga1768_backend --skip-engine --skip-golden
```

If `test_trunk_xbyak` is run without the model it passes its model-free blocks and then stops at the first GGUF open;
that is expected.

### 4. Get the model

Model: Hugging Face `Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE`, file `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf`,
**23,550,832,512 bytes**. Ask the human before downloading (23.5 GB).

```bash
pip install -U huggingface_hub            # use a venv or --break-system-packages as the system requires
mkdir -p models/qwen4-ternary
hf download Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE AitherZeal-35B-v2-PTQ1_0-MoTE.gguf --local-dir models/qwen4-ternary
stat -c %s models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf     # must print 23550832512
```

Optional image input (614 MB), same directory:

```bash
hf download Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE mmproj-Qwen4-35B-A3B-Q8_0.gguf --local-dir models/qwen4-ternary
sha256sum models/qwen4-ternary/mmproj-Qwen4-35B-A3B-Q8_0.gguf
# a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491
```

Other mirrors and the 13-part release are described in `models/README.md`. Check: the file size matches exactly; if
it does not, delete and re-download.

### 5. Run host-only (baseline) and verify

```bash
scripts/start_server.sh                     # background; BACKEND=host forces host-only
scripts/start_server.sh status              # prints /stats JSON
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"aitherzeal-35b","messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'
scripts/start_server.sh stop
```

Useful environment variables (all optional): `PORT` (8080), `HOST` (127.0.0.1; set `0.0.0.0` only with the human's
OK and set `API_KEY`), `CTX` (65536; 256K = `262144`), `THREADS`, `MODEL`, `BACKEND=auto|fpga|host`, `CACHE_GB`.
Full option list: `docs/server.md`. Command line without the script: `build-linux/bun-engine --help`.

First start is slow (13 GB table + 23 GB mapping, page cache cold). Wait for `/stats`; do not restart it in a loop.

Check: the chat request returns a JSON with non-empty `choices[0].message.content`. Record the reported tok/s from
`/stats`; do not invent numbers.

Optional hardening for memory pinning: raise the limit (`ulimit -l unlimited`, or `LimitMEMLOCK=infinity` in systemd)
and reserve hugepages (`sudo sysctl vm.nr_hugepages=256`).

### 6. Optional: FPGA 1768 boards

Prerequisites (human, hardware side; you cannot do these): board installed, `tf_shell.sof` loaded into the board (the
project never flashes it), BIOS: VT-d on, PCIe Gen3, MMIO above 4 GB; kernel command line contains
`intel_iommu=on iommu=pt`; warm reboot after loading the bitstream.

```bash
lspci -nn | grep -i 1172:e003                 # every board must be listed
sudo scripts/setup_linux_fpga.sh              # binds every 1172:E003 to vfio-pci (ask first), prints link speed + NUMA node
```

Check: each board prints `-> vfio-pci, link 8.0 GT/s PCIe x8`. If the link is lower, report it, do not continue.

Make the weight images for this PC. Board and CPU compute every matrix together; the shares must fit the CPU, so do not copy shares from somewhere else.
Needs `models/.../AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` (section 4), `ninja -C build-linux`, and about 11 GB of free disk space per board.

```bash
CARDS=1 bin/bun-engine board plan       # check: "CPU" shows a speed, "estimate" more tok/s than "CPU alone"
CARDS=1 bin/bun-engine board rank       # optional, 5 to 10 minutes. check: "counted : ... prompt and ... answer tokens". Own texts: board rank FILE FILE
CARDS=1 bin/bun-engine board pack       # check: the last line starts with "ready"
CARDS=1 bin/bun-engine board tune       # board bound, no server running, 15 minutes. check: the last line starts with "result"
```

- Report the whole output of `plan` and `tune`; all measurements are in `runs/board-tune.log`.
- Without `--alone` the shares are for half of the CPU, as `dual` divides it. If the board server is to run alone, use `--alone` with every command.
- `rank` counts which experts the model uses, because one board holds only about half of them. The server goes on counting in `runs/oracle/hotness_own.json`; a new
  `board pack` after some days of use can be a little faster. Without it every layer keeps the same number of experts on the board.
- Several boards: `CARDS=N` with every command. All experts fit then, so `rank` is not needed.

Run (the script uses the board automatically when one is bound to vfio-pci and the images exist; it reads their settings from `server.args` next to them):

```bash
BACKEND=fpga scripts/start_server.sh fg                # one board
CARDS=3 BACKEND=fpga scripts/start_server.sh fg        # three boards; images must be packed with CARDS=3
BACKEND=mock scripts/start_server.sh fg                # no board: a simulated one, to check images and settings (slow, 5 GB more RAM)
```

The first live run is the first real test of the VFIO transport. If `open()` fails its BAR0 contract check, stop and
report the exact message; do not retry blindly. More: `docs/linux.md`, `docs/multicard.md`.

#### Before the new FPGA core: three measurements

The new core ([reference](#new-fpga-core-the-whole-model-on-the-boards)) is only worth building on if these say so. Report all numbers.

1. **The GPUs alone, with Strata** ([section 7a](#7a-nvidia-gpus-with-strata-recommended-for-gpus)). Start it, then in a second terminal:
   ```bash
   bin/bun-engine bench --runs 3 --json strata.json
   bin/bun-engine bench --fill 200000                # the same behind a long prompt (takes long)
   ```
2. **Board to board**, two boards, today's bitstream, both bound to vfio-pci:
   ```bash
   build-linux/nc_probe --p2p          # goal: below 10 us. An IOMMU error means that the mainboard blocks direct writes: report it
   ```
3. **Probe bitstream**, one board. Needs Quartus Prime Pro 25.1 with a licence (ask the human) and several hours:
   ```bash
   third_party/tritfabric/fpga/shell/make_nc_probe.sh   # writes nc_probe.qsf and prints the build commands
   build-linux/nc_probe --live         # after the HUMAN has loaded nc_probe.sof and rebooted warm. Goal: "PASS" and at least 30 GB/s with IQ3_XXS and 8 tokens
   ```
   The build has never been tried. If Quartus reports an error in `nc_prims.sv` (DSP blocks), report the message word for word.

### 7a. NVIDIA GPUs with Strata (recommended for GPUs)

Since 29 December 2026 `start qwen` runs on [RustingStrata](#rustingstrata-the-third-engine); Strata is `start qwen --engine strata`.

[Strata](https://github.com/Niko1221/Strata) (MIT) is an engine written for models of this kind. `bin/bun-engine strata` fetches a pinned, unchanged version, lets Strata's own
setup install its ready-made engine and prepare the model, and starts it with settings for small cards. It [runs on a user's GTX 1660](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december); other cards are untested. Report errors word for word.

| Item | Need | Check |
|---|---|---|
| GPU | RTX 20 or newer, 6 GB or more. A GTX 16 (1660) works alone ([notes](#a-gtx-1660-computes-the-model), run by a user) or as second card (never run) | `nvidia-smi` lists it |
| Driver | 580 or newer. With an older one the script picks Strata's experimental CUDA 12 engine | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` |
| CUDA toolkit | not needed | - |
| Python | 3.10 or newer with venv; without it Strata's setup calls `sudo apt-get install` by itself, so check first | `python3 -c 'import venv, ensurepip, sys; print(sys.version_info >= (3, 10))'` prints `True` |
| RAM | 16 GB (target), also for the 256K window: experts that do not fit are read from the SSD (offloading), slower, not measured | `free -g` |
| Disk | SSD with about 50 GB free: 28 GB model, 20 GB prepared files | `df -h .` |

Ask the human before the first two commands: they download about 28 GB and 3 GB.

```bash
bin/bun-engine download UD-IQ3_XXS        # needs aria2 and the submodule
bin/bun-engine strata setup --dry-run     # check: "model   : .../UD-IQ3_XXS (yours, not changed)" and "--gpu N" with N = the fastest card
bin/bun-engine strata setup               # check: the last line starts with "ready"
bin/bun-engine start qwen --engine strata --dry-run       # check: "cards" names the right cards, "window" the wanted size
bin/bun-engine start qwen --engine strata                 # check: "ready   : http://127.0.0.1:8080/v1"; the first start takes a few minutes
```

The server runs in the background: `bin/bun-engine logs qwen` shows its output, `bin/bun-engine stop qwen` ends it. Then:

```bash
bin/bun-engine status                    # check: "qwen   ready"
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'     # check: a sensible answer
bin/bun-engine bench --runs 3 --json strata.json     # report the numbers
```

If the answer is nonsense, stop it and start it with `--helpers none` (main card only), then with `--set STRATA_SM75_PERF=0`, and report which of them helps.

**Two people at once:** does `--parallel 2` bring more tok/s in total, or does it only shorten the wait? Send the same two requests to both kinds of
server and compare the lines "in total":

```bash
bin/bun-engine bench --users 2 --json strata-queued.json        # server started as above (or with start-tuned.sh)
bin/bun-engine stop qwen && bin/bun-engine start qwen --engine strata --parallel 2
bin/bun-engine bench --users 2 --json strata-parallel.json
```

**Find the fastest settings** (stop the server first; about an hour, nobody needs to be there). It keeps what makes answers faster, and an exact
switch also when it only reads prompts 10 % faster:

```bash
bin/bun-engine stop qwen                  # tune starts and stops the server itself
bin/bun-engine strata tune                # report the whole output and runs/strata/tune.json
bin/bun-engine strata check               # check: "same answers". Otherwise leave out switches as it says
bin/bun-engine start qwen --engine strata                 # from now on: uses runs/strata/start-tuned.sh
```

`failed` behind a try is normal for settings that do not fit these cards. For both `strata tune` and `rusting tune`:

- Every try loads the model again, because the engines read these settings only when they start. `[7/31, about 80 min left]` shows how far it is.
- **Stopped?** Every result is saved at once (`tune-state.json`). The same command goes on from there; `--fresh` starts over. After an update of
  the engine or with other options it starts over by itself.
- `--quick` tries only what mattered on a user's GTX 1660: drafts, the GTX 16 rows, two switches, the window on the card.
- The first start only fills the file cache and does not count. "As set up" then runs twice, and a gain counts only if it is larger than the
  difference between those two and shows up in a second start as well.
- It warns if swap is in use or the disk is nearly full: both make the numbers jump.
- Stop it with Ctrl-C, or from another shell with `pkill -f "strata[.]py tune"`. Without the brackets `pkill -f` also hits the shell that runs it.

##### A GTX 1660 computes the model

6 GB, no tensor cores. Same commands as above. A user [runs it this way](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) with 31 GiB of RAM.

- Strata turns its faster prompt path for these cards on by itself: nothing to set.
- `tune` also tries `STRATA_SM75_PERF=0` and `STRATA_Q8_V70=1` (same answers), and offers `STRATA_SELECT_SIMT=1` (answers change a little: add it with `--set` yourself).
- Memory is the tight part. `tune` tries the smaller draft layer (0.4 GB less on the card). A monitor on another card frees more.

**All numbers in one report** (with the tuned settings, if there are any): `bin/bun-engine measure qwen` writes `runs/measure/qwen.md`, send this back.
It also measures behind a long prompt, with the window in 4 bits, with all experts copied into RAM and 2 requests at once, and notes the most RAM and swap in use. For an RTX 2060 or
GTX 1660 alone: [each card alone](#each-card-alone-at-256k-tune-and-measure).

**Two cards** can work together in three ways. `tune` tries them all:

| Option | Main card | Second card |
|---|---|---|
| default | the whole model and the most used experts | holds the next experts and computes them |
| `--helpers peer:N` | the same | also computes experts while a prompt is read |
| `--split 12 --pipeline` | layers 12 to 39 and the output | layers 0 to 11 with their experts; starts on the next step while the main card still checks this one |

**Large windows.** The default is 262144 tokens. What costs speed there, and what to change:

| Option | Effect |
|---|---|
| `--ctx 32768` | everything on the card: about as fast in a new chat, a little more room for experts |
| `--kv-resident N` | tokens of the window that stay on the card (32768; 8192 on a card of 8 GB or less, where `tune` also tries 16384 and 4096). `strata-*.log` in `runs/strata/src/terminal` says `OVERFLOW (too few resident cells)` if that is too little |
| `--kv q4_0` | half the space, answers change a little |
| `tune --fill 150000` | tunes behind a longer prompt than the default 70000 tokens; every such try takes several minutes |

##### Less RAM

Strata alone copies all experts into RAM and locks them there. A user [measured](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) 22 GiB in use that way,
and 7.7 GiB with RustingStrata, which writes about as fast (28-32 against 32-34 tok/s): it leaves the experts in the model file, and Linux caches them
in RAM that is free. Strata can do the same, so since 27 December `strata run` starts it that way. **Not run on a card yet.**

| What takes RAM | Strata alone | here |
|---|---|---|
| Experts not on the card | about 14 GB, locked | 0 locked. Linux caches them and gives the RAM back when a program needs it |
| Window of 256K (`--kv int8`) | 3.4 GB from the start | grows with the chat up to 3.4 GB, shrinks again with a shorter one |
| Parked chats | 40 % of the free RAM, up to 8 GB | up to 2 GB (about 150,000 tokens), older ones go to the SSD (a quarter of its free space at most) |
| n-gram table (11.5 GB) | locked in RAM if there is room | always read from the SSD |

| Option of `strata run` | For |
|---|---|
| `--ram file` | the default, above |
| `--ram N` | the most used N GiB of experts fixed in RAM, the rest in the file. The engine always leaves 4 GiB free |
| `--ram all` | Strata's own way, for 32 GB of RAM or more. `tune` also tries it and says if it is faster, without taking it |
| `-- --conversation-cache-mib N` | another limit for parked chats. A chat longer than the limit is read again when you come back to it |

- **The price:** Strata's card computes part of the missing experts itself, but only from locked RAM. With `--ram file` the CPU computes all of them, and
  answers can differ in a few words. Compare both with `bin/bun-engine measure qwen`: it measures `--ram all` too and notes the RAM of each.
- **After a start** the first answers are slow until the experts are in Linux's cache.
- **`free -h`:** the cached experts count as `buff/cache`, not as `used`; look at `available`.
- **Muse, `bantam`, `cluster`, `ternary` (llama.cpp):** earlier chats take 1 GB at most instead of llama.cpp's 8 GB, and 8 snapshots of the running chat are kept
  instead of 32. More: `-- --cache-ram 4096 --ctx-checkpoints 32`. [Measured](#3-this-fork-cpu-only) on a CPU.

<a id="strata-chat-cache"></a>
##### Chats that a program changes, and long prompts on a GTX 16

Since 29 December `strata run` sets four things that a user's server log asked for ([a day of an agent](#gtx-1660-server-day)). They are Strata's own options and take no more RAM. **None has run on a card yet.**

| What `strata run` sets | Why | Strata's own way |
|---|---|---|
| `--prompt-cache-spread` | a chat that its program changed some turns back goes on near the change. In the log it went back to its first 16,896 tokens and read up to 95,000 again | `--chat-cache plain` |
| `--prompt-cache-tail`, on one card | another question behind the same long text reads about one piece again, not up to 16,384 tokens | `--chat-cache plain` |
| `--conversation-cache-min-tokens 2048` | titles and summaries that a program asks for by itself take no place among the parked chats | `--chat-cache plain` |
| `STRATA_PREFILL_LAYER_MAJOR=0`, on a GTX 16 only | long prompts are read piece by piece, as short ones are: 303 against 146 tok/s in that log. Rounds differently from Strata's way for long prompts | `--set STRATA_PREFILL_LAYER_MAJOR=1` |

`bin/bun-engine logs --day` shows whether it helps: the share of the time that is reading, and whether a chat still goes "back to" one point.

**More speed from the PC itself:**

- **Monitor on another output:** `strata run` tells how much memory of the main card other programs use. A monitor on the second card or on the CPU's graphics frees it.
- **2 MB memory pages:** `strata run --ram all` prints the command with the right number. Ask the human (sudo). It needs 32 GB of RAM or more and works best right after booting.
- **Do not use** Strata's `STRATA_ROUTE_PRIOR`, `STRATA_ROUTE_TAIL_SKIP` or `STRATA_KVA` without the human's consent: they are faster because they change the answers.

**One board as well:** `CARDS=1 bin/bun-engine dual --strata` ([details](#two-servers-gpus-and-boards-side-by-side-dual)).

**Optional: guesses from your project** (for coding; [what it does and gains](docs/lookup.md)). Needs the CUDA toolkit (`nvcc`), CMake and a C++ compiler.
Never run on a real GPU: report errors word for word.

```bash
bin/bun-engine strata lookup build                           # check: the last lines start with "built" and "now"
bin/bun-engine start qwen --engine strata --lookup /path/to/your/project     # check: the engine log says "strata store: workspace ... files"
```

**Optional: the engine compiled here** instead of the ready-made one, from the same pinned source, unchanged. Only needed to change the engine
later ([the plan](#-plan)). Needs the CUDA toolkit (`nvcc`), CMake and a C++ compiler; the installed engine stays. It compiles with CUDA 12.8 for the
RTX 3060's generation (40 minutes on 2 CPU cores, less with more). For a GTX 1660 a user built it with CUDA 12.4 and
runs it: 33.4 tok/s, against 32.1 with the ready-made engine; never run on an RTX 3060.

```bash
bin/bun-engine strata build                                  # check: the last lines start with "built" and "now"
bin/bun-engine start qwen --engine strata --own                              # the same settings, our engine (stop a running one first)
bin/bun-engine measure qwen                                  # then also has the line "strata, our build" to compare
```

**Optional: a LoRA adapter** (a small trained add-on, for example for coding; [every step](docs/lora.md)). No adapter comes with this repository, and
nothing of it has run on a GPU. With an `adapter.gguf` for Qwen4:

```bash
bin/bun-engine lora merge adapter.gguf --name coder         # a copy of the model files with the adapter added; needs build
Q4_MODELS=$PWD/models/lora/coder bin/bun-engine strata setup --label coder
bin/bun-engine start qwen --engine strata --label coder                     # without --label: the model as it was
```

**The coding adapter to try** (issue #2), ready-made ([model page](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-DeepSeek-V4.1-Flash-Coding-Distilled-GGUF), 77 MB, Apache-2.0
by its card). Its card says: trained on 400 DeepSeek-V4.1-Flash examples, no benchmarks. **Untested here.** Every step, from the download (ask the
human first) to comparing the answers with and without it: [docs/lora.md](docs/lora.md#the-ready-made-coding-adapter-issue-2).

**Remove it:** delete `runs/strata`. Everything is in there: source, engine, settings, prepared model.

#### `fpga`: the fourth engine

Our own engine, written in C++: [TritFabric](https://github.com/flufy3d/TritFabric) (`third_party/`) with [our patches](patches/tritfabric). It runs one model, the ternary **AitherZeal** (a smaller-precision Qwen4 that
[answers worse](docs/faq.md#is-this-a-1-bit-model-how-good-is-it)), on FPGA 1768 boards, or without a board on the CPU alone. It was called `host` before; `start host` still works.

```bash
bin/bun-engine build-host                 # once; clang 17 or newer, cmake, ninja
bin/bun-engine download aitherzeal        # 23.5 GB, ask first
bin/bun-engine start fpga --dry-run       # check: a command, no error
bin/bun-engine start fpga                 # check: "ready   : http://127.0.0.1:8080/v1"
bin/bun-engine pool add aitherzeal        # or in the pool; it takes the boards of this PC, if there are any
```

| TritFabric, the project it comes from: i7-5820K, 32 GB RAM, 64K | Output, tok/s | Input, 64K new tokens |
|---|---:|---:|
| CPU alone | 15.3 | 19.7 minutes, older code (about 55 tok/s) |
| CPU + 1 board | 20.9 | 11.3 minutes (about 97 tok/s) |

- **Not for the target PC:** it wants 32 GB of RAM, and Qwen4 on the GTX 1660 is faster and answers better. With 16 GB `pool plan` warns.
- **Our Linux version has not run with the real model or a board.** The figures were measured on Windows ([details](#2-tritfabric-fpga-board-and-i7-5820k)).
- Setup of the boards: [section 6](#6-optional-fpga-1768-boards).

#### RustingStrata: the third engine

**The standard engine since 29 December 2026** for `start qwen`, `start muse`, `start share` and the [pool](#pool-engines); it was the third one added, hence the title.
[RustingStrata](https://github.com/RustingStudio/RustingStrata) 1.9.1 (by Vasyl Trefilov, [its own licence](patches/rustingstrata/LICENSE-RustingStrata)) is
written in Rust and takes the same model files. On gredo11dev's GTX 1660 (31 GiB of RAM) version 1.9.0 wrote about as fast as Strata with a third of the RAM.
**Our version with its patches has not run on a card yet.**

| Engine, UD-IQ3_XXS, 256K window, GTX 1660 | writes, tok/s | reads, tok/s | prompt | RAM |
|---|---:|---:|---|---:|
| RustingStrata 1.9.0 | 31.4-32.0 | 343-366 | 22.5K tokens; new to the engine? [Not certain any more](https://github.com/BenediktChlopik/bun-engine/issues/39) | 7.7 GiB |
| Strata, our build (`--own`), tuned | 28.3 | **154** | 16K tokens, all new | |
| the same, a chat that goes on | 33.1-34.5 | only the new part is read | up to 168K tokens | |
| Strata, ready-made | 32.1 | 133 | the short prompt of `tune` | 22 GiB |

If the figure for RustingStrata holds, it reads new prompts more than twice as fast. **That is the most useful thing to measure next** (step 3 below, both engines with the
same new prompt). A full 256K prompt and 16 GB of RAM are untested.

**What it needs:** an NVIDIA card with 6 GB ([GTX 1660](#1-qwen4-on-a-gtx-1660-16-gb-ram-256k-window) or [RTX 2060](#with-the-rtx-2060)), Rust 1.95 or
newer to build, the CUDA toolkit (the engine compiles its GPU code with `libnvrtc` when it starts) and the model files of UD-IQ3_XXS. `strata setup` is
not needed.

**1. Install and start:**

```bash
git submodule update --init third_party/rustingstrata
nix-shell shell-rusting.nix                     # NixOS only; brings Rust and the CUDA libraries
bin/bun-engine download UD-IQ3_XXS              # about 28 GB, ask first; not needed if the files are on the disk already
bin/bun-engine rusting build                    # several minutes; check: a line starting with "built   :"
bin/bun-engine start rusting --dry-run          # check: "card    :" names the right card, "command :" the model file
bin/bun-engine start rusting                    # check: "ready   : http://127.0.0.1:8080/v1"
```

**2. Tune** (optional, needs the card for itself):

```bash
bin/bun-engine stop rusting
bin/bun-engine rusting tune --quick             # about 18 starts. Check: "best    :" and "goal    :"
bin/bun-engine rusting tune --minutes 90        # every setting that can matter here, as far as 90 minutes go; the same command goes on another day
bin/bun-engine rusting tune                     # or to the end: about 75 starts on a 6 GB card. Uses what the runs before measured; Ctrl-C stops
bin/bun-engine rusting check                    # are the answers still the same? check: a line starting with "result  :"
bin/bun-engine start rusting                    # now with the tuned settings; after a stopped run: with its best so far
```

**3. Measure:** all settings in one report (`runs/measure/rusting.md`, takes long), or both engines on the same prompt of 22.5K tokens (column
"reading a long prompt" of the two reports):

```bash
bin/bun-engine measure rusting                  # in the window that was tuned (since 29 December); --ctx N for another
bin/bun-engine measure rusting --ctx 262144 --only =plain --fill 22500
bin/bun-engine measure qwen --only =strata --fill 22500
```

**After an update:** `git pull && git submodule update --init`, then `rusting build` again. With several PCs [on one of them is enough](#one-build-for-all-pcs).

- **Tuning, as for Strata:** `rusting tune` starts the model with one setting after the other, keeps what is faster without making something else slower, and
  writes `runs/rusting/start-tuned.sh`. `start rusting`, `start qwen --engine rusting` and `bench qwen --report` use it. **Tested with a stand-in engine only,
  never run on a card.**

  It judges by one turn of an agent (4,000 tokens read, 500 written), so reading and writing count together, and says at the end whether **30 tok/s
  writing and 300 reading** are reached. Gains are measured twice, `--fresh` and `--quick` work [as for Strata](#7a-nvidia-gpus-with-strata-recommended-for-gpus).

  **It looks at speed only.** A setting is dropped if writing behind a long prompt gets more than about 3 % slower, or reading 5 to 10 %. What changes the answers noticeably is told, not taken, and `rusting check`
  compares the answers afterwards; it does not judge whether they are good. **Not measured at all:** RAM and swap (only a warning when the figures jump), power, heat, how long the engine takes to start, and whether the
  PC stays usable meanwhile. With 16 GB of RAM the first one matters: a setting can win by a little and swap more.

  **How long it takes** (changed on 29 December, after a full run on an RTX 2060 took [4 hours for 105 starts](#rtx-2060-measured) and about 95 of them changed nothing):

  - **Settings that mostly change nothing share a start,** five at once. Only if that start is faster or slower than the best one are they tried in halves, down to the single
    setting. About 75 starts instead of 110 on a 6 GB card; `--each` tries every one alone as before. Two settings whose effects cancel each other exactly are missed this way.
  - **The settings for one chat are written first,** after about 57 starts. Then it goes on behind a prompt of 120,000 tokens and with several chats at once, and says so: Ctrl-C there loses nothing.
  - **Every gain is written at once.** A run that you stop leaves `start rusting` its best so far, not nothing. The file of a finished run before it is kept as `start-tuned.sh.before`.
  - **`--minutes N`** stops by itself when the time is up, and the same command goes on from there another day.
  - Each start still loads the model again (2.4 minutes a start on that RTX 2060). Both engines read their switches only when they start.

  **Before the first start it names what holds this PC down** whatever the settings are, and changes none of it: swap in use, too little RAM for the model file, and the limits of
  `bin/bun-engine hardware`: a card in a slot with too few lanes, RAM below its rated speed or as one module, the CPU governor `powersave`, and since 29 December also video memory
  taken by a desktop and an IOMMU that translates every copy to the card.

  **Progress is saved** after every try (`runs/rusting/tune-state.json`). The same command goes on after a stop, and the full run also uses what a finished `--quick` measured. After
  `rusting build`, with another model file or with other options it starts over, because old results would not count then.

  | What it tries | kept or only told |
  |---|---|
  | no, 2 or 3 MTP drafts (it starts with one), up to 3 while the draft layer is 50 or 80 % sure ([Strata's rule](#strata-for-the-3060); 30 % too if 50 was the better one, and 50 once more at the end with the settings found since), drafts from the text, DraftBridge, SpecFit | kept if faster |
  | prompts in pieces of up to 1024, 2048 or 4096 tokens that borrow the experts' room (our patch 16), or always 512, 1024 or 2048 in a buffer of their own, the engine's own way: on a GTX 1660 SUPER with 16 GB of RAM [2048 read 550 tok/s and wrote 53](https://github.com/nicoloproietti/qwen4-gtx1660), with a 2-bit file | kept if faster |
  | the build for every CPU with AVX2 against the one for this PC's CPU, if you made it: `bin/bun-engine rusting build --any-cpu`, about 5 minutes. On an i5-10400 it [wrote 22 % faster](https://github.com/nicoloproietti/qwen4-gtx1660); unknown for a Ryzen | kept if faster |
  | 256 instead of 512 MB of video memory kept free, so more experts fit | kept if a long prompt still runs |
  | CPU threads, pinned threads, the n-gram table from the SSD, how experts change places, the window search | kept if faster |
  | 85, 43 and 170 MB of the window on the card, as much as 8,192, 4,096 and 16,384 tokens take: 8,192 was the best size with Strata on a GTX 1660 ([#39](https://github.com/BenediktChlopik/bun-engine/issues/39)) | kept if faster |
  | our [patches](RUSTING_PATCHES.md) that are off: a prompt buffer of its own that holds experts in between (instead of borrowing their room), an own reader for the SSD, computing while it reads, drafts by the experts on the card | kept if faster |
  | our patches that `rusting run` sets on a small card, each once without it | left out if that is faster |
  | weak experts left out while drafts are checked (`STRATA_COPRUNE`), experts on the card preferred (`STRATA_ROUTE_NEAR`), `--tail-skip 6`: **the answers change** | only told |
  | behind a prompt of 120,000 tokens (`--far N`, 0 = never): the attention loads only the cells it has picked, from token 65,536 or 102,400 on; the whole card searches the window while it writes ([patch 30](RUSTING_PATCHES.md)). Each of these tries reads for 2 minutes on an RTX 3060, about 7 on a GTX 1660 | kept if faster |
  | on a card above 8 GB: the window in RAM instead of on the card | kept if faster |
  | prompts with the card alone (`--no-prefill-cpu`): below 24 GB the CPU [helps to read](#hardware-load) by itself | left out if reading is faster without |
  | two free cards: each one alone against one model on both, which is the start now | kept if faster |
  | the window in 4 instead of 8 bits or the other way round, the window's search index in half floats (answers change a little), `--arena` (17 GB of RAM); with `--plain` or `--boards` also `--prefill-cpu` | only told |
  | on an RTX 2060: prompts in integers, on its tensor cores or without them; they are then rounded as on a GTX 1660. And the search of a long window on the tensor cores ([patch 32](RUSTING_PATCHES.md)), behind 22,500 and 120,000 tokens | kept if faster |
  | with `--cards`: 40 or 60 % of the layers on the first card | kept if faster |
  | with FPGA boards in the PC: [`--boards`](#rusting-boards), one and all of them; **answers can get worse** | only told |

  Without `--quick` it tries every patch that fits the card. The line `patches :` at the end says what became of each: turned on, stays on, no gain, only told.

  **At the end of a full run** it starts the best setting twice more. Once with the engine's own clock in every piece of a prompt: the line `reading    :` says how much of the time the card
  computes, how much goes into copying experts to it, and what that means. And once with [`--shelf`](#chats-on-the-ssd) in a folder of its own, stopped and started again: how long
  does the same chat of 16,000 tokens take after a restart? That is the first run of patch 37 on a card; it only tells the result.

  At the end it runs the best setting as a server in use, as [#39](https://github.com/BenediktChlopik/bun-engine/issues/39) did: an unseen prompt of 16,000 tokens, then the next turn of the same chat with 2,800 new ones. It
  shows both speeds, the time to the first word and, on a GTX 16, Strata's figures from there (154 and 28.3 tok/s; next turn 310 and 33.1). For an RTX 2060 there are none yet.
  `--quick` tries what gained there: 1 and 2 drafts, up to 3 while the draft layer is 50 % sure, DraftBridge, experts that change places later, 85 MB of the window on the card. **With less than 24 GB of RAM** both runs start from the bigger prompt pieces that `rusting run` sets, not from the 512 tokens that were best with 31 GiB, `--quick` also lets experts change places four times as often (+3 % on a GTX 1660 SUPER with 16 GB), and no run tries to keep the experts in the file cache. `--fill 70000` measures behind as long a prompt.

  | every other setting of the engine that can matter on this card: how prompts place and copy experts, prompts [layer by layer](#several-users-at-once-and-faster-prompts-which-papers-fit), kernel shapes, how the CPU waits for the card, huge pages, the CPU's part of a window in RAM | kept if faster, only told where answers change a little |
  | at the end 2, 4 and 8 chats at once with patches 19, 21, 22, 24 and 31: total speed, how long a short message waits behind a long prompt, a second question about the same text | written to `runs/rusting/start-tuned-users.sh`; `start rusting --users N` uses it |

  What it leaves out, and why, is listed in [`rusting_tune.py`](scripts/rusting_tune.py) (`LEFT_OUT`); a test compares that list with the engine's source.

  `rusting tune --prompt` works on reading alone, on top of the above, with prompts of 8,000 tokens (`--goal N` stops at N tok/s). The engine's own search
  is `rusting calibrate`; it only uses prompts of up to 2,048 tokens. `--kv-host all` keeps the window in RAM. In the engine's own table for a GTX 1660 SUPER at 256K
  that is the fastest choice, best with `--chunk 2048` (UD-IQ2_XXS, 44.3 tok/s), which `tune` tries.
- **Which card:** the first GTX 16 in the PC, else the first card. `--main N` (as `nvidia-smi -L` counts) picks another one.
- <a id="rusting-boards"></a>**FPGA boards as helpers (`--boards N`).** The boards hold whole expert layers and compute them in place of the CPU
  ([patch 25](patches/rustingstrata/README.md)). One board takes 10 of the 40 layers, two 21, three 31, four all.

  ```bash
  bin/bun-engine rusting build --boards        # once; clang 17 or newer, cmake, ninja (NixOS: in nix-shell). Check: "built   :"
  bin/bun-engine rusting build                 # the engine, with patch 25
  bin/bun-engine start rusting --boards 1      # check in "logs rusting": "FPGA boards: the experts of 10 of 40 layers"
  bin/bun-engine rusting tune                  # tries them too, if boards are in the PC
  ```

  - First bind the boards ([section 6](#6-optional-fpga-1768-boards), only the first block; no weight images are needed).
  - **Answers can get worse:** the boards compute in 4 bits (Q4_K), so the 3-bit experts are rounded once more. In a test with random weights the results of a layer were 4 % off, and 13 % in
    layers in IQ4_XS (24-39 of our file; used only from three boards on). `tune` therefore only tells what the boards would give. How much answers suffer is not measured.
  - **What to hope for:** about 0.35 GB of RAM less for each layer on a board while the model writes, which counts with 16 GB. By our estimate one board needs about 0.15 ms for an expert: not faster
    than a good CPU that has it in RAM, but faster than the SSD. **Prompts do not get faster**, there the graphics card computes the experts.
  - If a board fails, the CPU goes on by itself. In the pool: `pool add qwen --engine rusting --gpus 0 --boards 1`.
  - Tried with simulated boards and a simulated card (`BUN_ENGINE_FPGA="--fpga-mock"`), **never on real ones.**
- <a id="rusting-loops"></a>**Middle layers in loops (`--loops 2` or `3`).** Every token goes two or three times through layers 12 to 27, with a small trained adapter in between, so the model thinks a little in its layers
  instead of in words ([patch 27](patches/rustingstrata/README.md), from [pull request 268](https://github.com/RustingStudio/RustingStrata/pull/268) of RustingStrata, rebuilt). Off without the option.

  ```bash
  bin/bun-engine download loops                # two adapters, 47 MB, MIT. Check: "checksum ok" twice
  bin/bun-engine rusting build                 # the engine, with patch 27
  bin/bun-engine start rusting --loops 3       # check in "logs rusting": "layers 12..28 run 3 times"
  ```

  | | normal | `--loops 2` | `--loops 3` |
  |---|---:|---:|---:|
  | tok/s writing / reading, measured by [the pull request](https://github.com/RustingStudio/RustingStrata/pull/268) on an RTX 4070 Ti (Q4_K_M) | 99 / 959 | 76 / 882 | 59 / 673 |
  | RAM for the window at 256K, once a chat is that long | 2.7 GB | 3.8 GB | 4.9 GB |
  | experts on a 6 GB card at 256K (simulated) | 1,871 | 1,687 | 1,530 |

  - **What to hope for,** by the adapter's [makers](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (version 2.2, three loops): about half the thinking tokens in planning and in repairing code, none saved in hard maths and contest coding.
    **Answers do not get better:** 82.6 against 82.0 % right, which is chance. Two loops were a little worse than three (81.0 %).
  - An [independent test](https://huggingface.co/datasets/akhilaaa3/qwen4-35b-looped-vs-stock-eval) of version 1.0, on maths and contest coding, found as many right answers (368 of 475 each), no shorter thinking and half the speed. The pull request
    also used 1.0; there three loops missed 14 of 21 repeated tool calls behind 128K tokens. Whether 2.2 does better is not known: **be careful with agents and long chats.**
  - It works with the window in RAM, drafts, several chats, two cards (the looped layers stay on one) and FPGA boards. Patches 20 and 24 pause with it. `tune` does not try it, because it only costs tok/s;
    `rusting tune --loops 3` finds the best settings for it. In the pool: `pool add qwen --engine rusting --gpus 0 -- --loops 3`.
  - Checked on a simulated card with drawn adapters, **never with the real adapter or on a real card.**
- <a id="rusting-muse"></a>**Muse Glimmer 30B** ([engine's notes](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/MODELS.md#muse-glimmer-15-30b)). `start muse` runs it here since 29 December; `start muse --llama` runs it on llama.cpp.

  ```bash
  bin/bun-engine download muse             # 11.7 GB, ask first. Another file: MUSE_MODEL=/path/file.gguf
  bin/bun-engine start muse --dry-run      # check: "muse    :" says the window, "command :" names the file
  bin/bun-engine start muse
  ```

  - **What the engine cannot do with Muse** (read off its source): it answers one request at a time, always takes the likeliest word (no temperature), and sends the answer only when it is complete, also to a
    program that asks for a stream. The CPU computes the attention, so it gets slower the longer the chat is.
  - **Window:** it lies in RAM in 32 bits, about 27 KB a token and only as far as the chat has grown: 1.7 GB for 64K, 7 GB for 256K. So 64K is the default below 24 GB of RAM; `--ctx N` wins.
  - **Cards:** all of them, the largest first; `--main N` for one. What does not fit is computed by the CPU. 300 MB of each card stay free (`--vram-margin`).
  - **Drafts** with Meta's draft model (`download muse-dflash`): `start muse -- --draft-model FILE`. Pictures need Muse's own image reader: `-- --mmproj FILE`. Neither was tried.
  - **Never run with these settings,** not on a card and not with a small model, and no speed is known. For long chats, live output or the most tok/s take `--llama`.
- <a id="rusting-vision"></a>**Pictures (vision).** Qwen4 reads photos, screenshots and scanned text with a second file, the image reader. Once it is there, `start rusting` uses it by itself.

  ```bash
  bin/bun-engine download vision               # 614 MB, ask first. Check: "checksum ok"
  bin/bun-engine start rusting --dry-run       # check: "pictures: on, .../mmproj-Qwen4-35B-A3B-Q8_0.gguf"
  bin/bun-engine start rusting
  echo "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$(base64 -w0 photo.png)\"}},{\"type\":\"text\",\"text\":\"What is in this picture?\"}]}]}" \
    | curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d @-
  ```

  - Any chat program that sends pictures to an OpenAI address works too (`image_url`: PNG, JPEG or WebP, inside the request or as a public web address). The [pool](#-several-models-the-pool) passes them on.
  - **It costs nothing without a picture:** the file is only opened while one is read. Then the card needs about 250 MB for a 1920x1080 screenshot and 430 MB for the largest picture (by the engine's formula). A 6 GB card has about 570 MB
    free at 256K (simulated). If there is too little, in a very long chat or beside another program, the CPU reads the picture instead: slower, the same answer up to rounding. A `--vram-margin` of your own is kept free as well.
  - **Time:** the engine's authors measured 4.1 to 4.5 s for 1024x768 on an RTX 3060 and 24 s on a CPU with 12 threads ([VISION.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/VISION.md)), with another model's
    reader of the same kind. A 1920x1080 screenshot then counts as about 2,000 tokens of the prompt. A picture that stays in the chat is not read again.
  - **Smaller and faster:** `start rusting --set STRATA_IMAGE_MAX_TOKENS=1024` shrinks big pictures (default 4096; 160 MB on the card). Small text gets harder to read.
  - **A chat with a picture writes without MTP drafts,** so a little slower. The first text chat after it is read from the start.
  - **Off:** `--vision off`. Another file: `--vision FILE`. Not with `cluster --deepseek`.
  - Checked on a simulated GTX 1660 with a tiny model and drawn pictures ([how](RUSTING_PATCHES.md#what-was-checked)), **never with the real reader or on a real card.**
- <a id="rusting-addons"></a>**Add-ons for Qwen4-35B-A3B,** small files that go with the model you have (searched on 28 December 2026):

  | Add-on | What for | Size | Here |
  |---|---|---|---|
  | [Image reader](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (mmproj) | pictures | 614 MB | `download vision`, [above](#rusting-vision) |
  | MTP draft layer | faster writing | in the model file | on by itself, [`--mtp`](#rustingstrata-the-third-engine) |
  | [Loop adapters](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) | shorter thinking | 47 MB | `download loops`, [`--loops`](#rusting-loops) |
  | [DFlash2 draft model](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP) | other drafts, up to 7 at once | 431 MB (`download dflash2`) | `rusting run --dflash`, or let `rusting tune` compare it: faster for code elsewhere, slower than MTP on an RTX 3060 ([both](#rusting-dflash)) |
  | [Coding adapter](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-DeepSeek-V4.1-Flash-Coding-Distilled-GGUF) (LoRA) | coding | 77 MB | `start rusting -- --lora FILE.gguf`, not tried; with Strata: [`lora merge`](#7a-nvidia-gpus-with-strata-recommended-for-gpus) |
  | [Pi adapter](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) by Hugging Face (LoRA) | the Pi coding agent: as many tasks solved, by its makers 9 to 33 % fewer tokens written | not stated | has to be converted to GGUF first, not tried |
  | [Embedding adapter](https://huggingface.co/tensorninja2/qwen4-35b-a3b-embedding-1) | search in files | not checked | no, only for the engine NInfer. Use [`embed`](#embeddings-for-search-in-your-own-files) |
  | [Japanese adapter](https://huggingface.co/tak633b/qwen4-35b-a3b-ja-memt-lora) (LoRA) | Japanese, experimental | 23 MB | would need converting, not tried |

- <a id="rusting-three-cards"></a>**An RTX 3060 beside the GTX 1660 and the RTX 2060 in one PC:** the same two ways, for three cards.

  ```bash
  bin/bun-engine pool mode per-card --engine rusting     # a Qwen4 on each card, "all" is one name for them. Check: "all   whichever of ..."
  bin/bun-engine start pool                              # requests with "model": "all"
  bin/bun-engine start rusting --gpu all                 # or: one Qwen4 over all three. Check: "cards   : ... GTX 1660, ... RTX 2060, ... RTX 3060"
  ```

  - **One on each** answers three chats at once. It wants more than 16 GB of RAM: the pool warns below 24 GB.
  - **One over all three** suits 16 GB of RAM: the cards have 24 GB together, by our estimate room for nearly the whole model with its window. So the window then lies on the cards in 8 bits,
    each card holding that of its own layers, and not in RAM as with the two small ones. The RTX 3060 comes last, because the last card also computes the output and the drafts.
  - Cards in different PCs: [next to each other through the network](#rusting-three-pcs). **Never run with three cards;** only the plan and the commands were checked.
- <a id="rusting-two-cards"></a>**An RTX 2060 and a GTX 1660 in one PC: one model on each, or one model on both.**

  | | One model on each card | One model on both cards |
  |---|---|---|
  | for the pool, without Muse | `bin/bun-engine pool mode per-card --engine rusting` | `bin/bun-engine pool mode bundled --engine rusting` |
  | without the pool | `start rusting --main 0` (one card, one server) | `bin/bun-engine start rusting --gpu all`, or `--gpu 1,0` |
  | what you get | two servers (`qwen`, `qwen2`), each as fast as its card | one server, its layers divided |
  | experts in the video memory at 256K, simulated | 1,706 of 10,496 for each | **5,618 of 10,496** (3,276 and 2,342) |
  | RAM | two windows, two caches for chats; the model file is mapped once for both | one window, divided over the cards |

  With one model on both, the cards work one after the other: the gain is that fewer experts come from the CPU, not twice the speed. The last card also computes the output and the
  drafts, so `all` puts the GTX 16 first. `--split 40,60` sets the layers per card by hand, `bin/bun-engine rusting tune --cards all` tries that too. **On 16 GB of RAM one model on both is the safer
  choice;** what two servers need there is not measured. Then `bin/bun-engine start pool` (check: `ready   : qwen`). Checked with two simulated cards (right answers), never on real ones.

  **Since 29 December a free second card joins by itself,** so that it does not idle: `start qwen` without `--gpu` takes the usual card and every other one with 4 GB or more, below 24 GB, of which programs hold
  less than 1 GB (no game, no other model). The start says so (`every free card joined by itself`). One card only: `--gpu N` or `--main N`. Only for one chat: with `--users`, `--plain`, `--boards`, `--loops`,
  `--rpc` and in the pool it stays on one card, because nothing else was tried with two simulated cards. `rusting tune` measures each card alone against both and keeps the faster.
- **Model files elsewhere:** the [usual folders](#1-qwen4-on-a-gtx-1660-16-gb-ram-256k-window) are searched. Otherwise `Q4_MODELS=/folder` (it holds `UD-IQ3_XXS/`), or `RUSTING_MODEL=/path/file.gguf`.
- **256K is the default.** What that needs on your card is set by itself ([table](#all-three-cards-best-settings-several-users-window)): on 8 GB or less `--kv-host all --chunk dynamic` (the window in RAM, in 4 bits below 24 GB of RAM, else in 8), below 24 GB
  `--kv q8 --chunk dynamic`, on both one MTP draft and the switches of [our patches](patches/rustingstrata/README.md). Your own values win. `--plain` leaves our switches out and takes `--chunk 512`, what gredo11dev measured
  ([#24](https://github.com/BenediktChlopik/bun-engine/issues/24)): try it if the engine does not start or a prompt ends in an error.
- **The CPU helps to read** on every card below 24 GB (the engine's `--prefill-cpu`, set since 29 December; [why](#hardware-load)). Answers can differ a little with it, also between two runs.
  Without: `start rusting --no-prefill-cpu`. `--plain` and `--boards` leave it out too.
- <a id="rusting-patches"></a>**What our patches change on a 6 GB card at 256K.** The plan of the memory is simulated with the real model's shapes, 250 MB of the card used by other programs and one MTP draft:

  | | 1.9.1 as it is | with our patches |
  |---|---:|---:|
  | experts on the card | 0 (without drafts about 30 of 10,240) | 1,706 of 10,496, 2,269 MB |
  | tokens of a prompt read at once | 512 | up to 2,048 |
  | RAM for the window, per chat | 2,720 MB, always | 170 MB, up to 2,720 MB as the chat grows |
  | chats at once with 256K each (`--parallel`) | 1 | 3 planned, 510 MB of RAM at the start |

  The first row is a fault of 1.9.1: it counts the window in RAM as video memory. 1.9.0 does not have it. On the CPU the experts of this file are read and
  computed about 1.9 times as fast (3.8 → 7.3 GB/s, measured on two cores of an Intel Xeon with the code that a Ryzen uses). **None of this has run on a
  graphics card, and the effect on tok/s is not measured.** Bigger pieces helped others: 618 → 1,120 tok/s from 512 to 2,048 on an RTX 3060 Laptop with 6 GB
  ([#222](https://github.com/RustingStudio/RustingStrata/issues/222)).
- **Several chats at once:** `bin/bun-engine start rusting --users 2`, with [switches of its own](#several-users-at-once-and-faster-prompts-which-papers-fit). Each has the whole 256K window, its RAM grows with its length, and chats put aside may take 2 GB of
  RAM on a PC with less than 24 GB (`-- --cache-ram N` in MB). MTP drafts then help only while a single chat writes ([patch 33](RUSTING_PATCHES.md)): set on an RTX 3060, elsewhere with `--mtp 1`. A chat's last reply is not read again ([patch 29](RUSTING_PATCHES.md)).
- **From another PC:** `Q4_HOST=0.0.0.0 bin/bun-engine rusting run`. There is no key and no encryption: trusted LAN only. The line `network :` shows the
  address for the other PC. Since 29 December the launcher tells the engine this PC's own names and addresses; before, it answered `403 bad Host header`
  ([#46](https://github.com/BenediktChlopik/bun-engine/issues/46)). In a container or behind a proxy it cannot know the name you use: `STRATA_ALLOWED_HOSTS=192.168.1.20,tower` before the command.
- **More speed, not measured, answers can differ slightly:** `--fast`. Also unmeasured: `--bridge`, `--specfit` and the [switches of our patches](patches/rustingstrata/README.md),
  off by default except [those for 6 GB](#rusting-patches). One alone: `rusting run --set STRATA_EXPERT_TIERING=1`. `rusting tune` tries every one.
- **Version: 1.9.1, meant to be as fast as 1.9.0.** 1.9.1 alone wrote 4 % slower on a GTX 1660 SUPER: it keeps about 66 MB of the card free for a copy
  of the model's state, so 442 instead of 483 experts fit ([#656](https://github.com/RustingStudio/RustingStrata/issues/656)). 1.9.0 took that room out of its safety margin later.
  [Our patch 02](patches/rustingstrata/README.md) puts the copy into the RAM, so the experts get the room back and the margin stays whole; `rusting run` turns it on for a
  card of 8 GB or less (`STRATA_SAVED_HOST=0` turns it off). At 256K patch 13 matters more ([above](#rusting-patches)). **Worked out from the source and checked without a card; the speed is not measured.** The daily
  engine job leaves the version alone. The figures from a GTX 1660 on this page are from 1.9.0.
- **Compare with 1.9.0:** build it from its own folder, then run the same measurement with each:

  ```bash
  git clone --depth 1 -b v1.9.0 https://github.com/RustingStudio/RustingStrata ../rusting-1.9.0
  RUSTING_SRC=$PWD/../rusting-1.9.0 RUSTING_DIR=$PWD/runs/rusting-1.9.0 bin/bun-engine rusting build
  m() { RUSTING_DIR=$PWD/$1 MEASURE_DIR=$PWD/$1/measure bin/bun-engine measure rusting --ctx 262144 --only =plain --fill 22500 $2; }
  m runs/rusting-1.9.0 "-- --plain"; m runs/rusting; m runs/rusting; m runs/rusting-1.9.0 "-- --plain"   # both twice, in this order: the PC gets faster while it warms up
  ```
- **Beside the others:** once it is built, `bench qwen --report` measures it next to Strata and llama.cpp on the same prompts. `start qwen` then says if another one was
  faster ([how](#which-engine-start-takes)).
- **Remove it:** delete `runs/rusting`.

##### All three cards: best settings, several users, window

Researched on 28 December 2026 with ten agents, about 120 web pages: [full report](<reports/Qwen4 in RustingStrata on three small cards.md>), [notes](research_notes/rustingstrata_three_cards/).
**Nobody has published these steps for UD-IQ3_XXS with 1.9.1, and we have run none of them on a card.** All rows are for a window of 256K and 16 GB of RAM.

| | GTX 1660, 6 GB | RTX 2060, 6 GB | RTX 3060, 12 GB |
|---|---|---|---|
| window | 4 bits, in RAM | 4 bits, in RAM | **8 bits, on the card** |
| drafts per step | 1 | 1 | 1, then try 2 |
| tokens of a prompt read at once | 2,048 | 4,096 | 4,096 |
| `STRATA_CUDA_QSA_GATHER=65536` for long prompts | try it, small gain likely | try it, never measured | yes: 781 → 950 tok/s at 128K ([#377](https://github.com/RustingStudio/RustingStrata/pull/377)) |
| users at once | 1, the others wait | 1, the others wait | 4, with 64K each; a chat that writes alone drafts |
| long windows | | tensor cores for the search: `rusting tune` tries them | |
| experts on the card, simulated | 1,722 of 10,496 (16 %) | 1,681 (16 %) | 4,200 (40 %) |
| time to read a full window | about 20 minutes, estimated | not measured | about 5 minutes, with a similar file |

**`bin/bun-engine start rusting` now sets all of this by itself** (`--dry-run` shows it), except several users: `start rusting --users 4 --ctx 65536` on an RTX 3060. The window is in 4 bits only on a 6 or 8 GB card in a PC with less than 24 GB of RAM;
`--kv q8` keeps it in 8. `--plain` leaves everything out. `rusting tune` compares each of these settings on your card, and says at the end whether several chats at once write more in total than a queue.

The chapters below hold what the ten agents found: [measured speeds](#what-others-measured), [experts on the card](#how-much-of-the-model-lies-on-the-card), [the window](#the-window-256k-in-8-or-4-bits),
[reading](#reading-long-prompts), [writing](#writing), [16 GB of RAM](#with-16-gb-of-ram), [several users](#several-users-on-one-card), [preserved thinking](#preserved-thinking), [chats on the SSD](#chats-on-the-ssd), [replies in circles](#replies-that-go-in-circles), [a program hangs up](#a-program-hangs-up), [early exit, router, reading ahead](#early-exit-router-reading-ahead-what-works-without-training), [what we built](#what-we-built-from-it), [open questions](#open-questions). For two PCs see [below](#rusting-two-pcs).

###### What others measured

All from December 2026, by other people with other files. Read them as sizes, not as a race. "940 → 2,071" means before and after a change. The figures of a GTX 1660 with our file are [above](#rustingstrata-the-third-engine).

| Card, RAM of the PC | Engine and file | Window | Reads, tok/s | Writes, tok/s |
|---|---|---|---|---|
| RTX 3060, 29 GB | RustingStrata 1.6.1, **our file**, 1 draft | 128K, 8 bits | | 64-72 with 6,000 to 120,000 tokens in it ([video](https://www.youtube.com/watch?v=3n3b53zAclI)) |
| RTX 3060, 32 GB | a [fork](https://github.com/nzxl101/RustingStrata/tree/rtx3060-12gb-qwen4-35b), UD-Q4_K_XL, 1 draft | 256K, 16 → 8 bits | 374 with small pieces | 52 → 72-73 |
| RTX 3060 | RustingStrata with extra patches and the gather switch, GSQ-RCO IQ3_XXS, 1 draft ([#400](https://github.com/RustingStudio/RustingStrata/pull/400)) | 256K, 8 bits | 1,003-1,048 at 128K, 889-913 at 250K | 71-86 at 128K, 64-77 at 250K |
| RTX 3060, 32 GB | RustingStrata 1.8.4, GSQ-RCO IQ3_XXS, 2 drafts ([#456](https://github.com/RustingStudio/RustingStrata/issues/456)) | 512K, 8 and 4 bits | | 66-70, short chats |
| RTX 3060, **16 GB** | **Strata** 0.1.77, GSQ-RCO IQ3_XXS ([8](https://x.com/DogukanUrker/status/2130286285990625316) and [12 December](https://x.com/DogukanUrker/status/2131687368931369432)) | 256K, 4 bits | about 1,500 | **121-125** in short chats, 68-70 with 240,000 tokens |
| the same PC | llama.cpp, the same file | 256K | | 59 in short chats, 46 with 250,000 tokens |
| GTX 1660 SUPER, 256 GB | RustingStrata 1.8.6, UD-Q4_K_XL, 1 draft ([#565](https://github.com/RustingStudio/RustingStrata/issues/565)) | 256K, 8 bits, in RAM | 317 up to 79K, 271 up to 137K | 48, and 44 with 137,000 tokens |
| RTX 2060, 31 GB | RustingStrata 1.8.1, GSQ-RCO IQ3_XXS, no drafts ([commit](https://github.com/x-Pepsy/RustingStrata/commit/12f4e9e03afc7f26b3f326db90390ba5ca936d3b)) | 8 bits | 366, only 1,024 tokens | 54, only 32 tokens |
| RTX 2080 SUPER 8 GB, 64 GB (same generation as the RTX 2060) | a [fork](https://github.com/marcomartini97/RustingStrata/commit/a258fd47), GSQ-RCO IQ3_XXS, no drafts | 256K, 8 bits | 940 → 2,071 at 262K | 62 → 75.5 |
| RTX 3050 Laptop 6 GB, **16 GB** | [PolyStrata](https://github.com/vecszn/polystrata/blob/87afe1f70f117a9c64854f31dcf02edc441970ec/docs/bench-results/2026-12-18-community-rtx-3050-6gb-laptop-gpu-qwen4-35b-a3b-gsq-rco-iq2-s/README.md), GSQ-RCO IQ2_S, leaves out weak experts | 128K, 4 bits | 535-876 | 48-52 |

**For one fast chat on an RTX 3060, Strata is ahead.** What RustingStrata has over it is several chats at once with these files ([#11881](https://github.com/Niko1221/strata/issues/11881)). With 16 GB of RAM both owners took the smaller GSQ-RCO file for Strata.

###### How much of the model lies on the card

Experts are the parts of the model that move between card and RAM. A few of them do most of the work: in [JetBrains' coding sessions](https://blog.jetbrains.com/junie/2026/12/qwen4-35b-junie-local/) 10 % of them served more than half of the look-ups, and 45 % served 93 %.
So the first ones that fit count most. On an RTX 3060 with a 256K window (our own simulation of the memory plan, of 10,496 experts; it says nothing about speed):

| Window | Experts on the card | with our memory switches |
|---|---:|---:|
| 16 bits, on the card (the engine's default) | 1,330 (13 %) | |
| **8 bits, on the card (our launcher)** | 3,312 (32 %) | **4,200 (40 %)** |
| 4 bits, on the card | 4,371 (42 %) | 5,176 (49 %) |
| 8 bits, in RAM | 5,150 (49 %) | 6,246 (60 %) |

Only the step from 16 to 8 bits is measured (+39 % writing). Whether the next ones pay is open: the owner of the fork gained nothing from still more experts, while in [another engine](https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/research/qwen4/q3.18-gpu-resident-nvfp4-eval.md)
1.7 GB more for them brought 15 %, and a window in RAM cost 7 % writing and 15 % reading. `rusting tune` tries both ways to make room: the window in RAM it keeps if that is faster, the one in 4 bits it only reports, because answers change a little.

###### The window: 256K, in 8 or 4 bits

| Stored in | Room at 256K | Distance from 16 bits | Remark |
|---|---:|---:|---|
| 16 bits (`f16`) | 5,120 MiB | 0 | too large for these cards |
| 8 bits (`q8`) | 2,720 MiB | 0.009 | two equal runs already differ by 0.004 |
| keys in 8, values in 4 bits (`--k q8 --v q4`) | 2,080 MiB | 0.013 | failed on long prompts up to 1.8.8; [repaired](https://github.com/RustingStudio/RustingStrata/commit/fa8036a7), no run published since |
| 4 bits (`q4`) | 1,440 MiB | 0.017 | [19 of 19](https://github.com/RustingStudio/RustingStrata/issues/222) test questions right, as with 8 bits |

- The distances come from [another engine](https://github.com/simplexai-labs/polystrata/pull/1219) with a similar file; lower is better. In [three filled windows](https://github.com/KyokoTanaami/strata-relic/blob/main/benchmarks/long_context_512k/SUMMARY.md) of 128K, 256K and 512K in 4 bits both hidden codes were found (Strata on an RTX 3060).
- **A long chat hardly writes slower** (48 against 44 tok/s in the first table). Only 10 of the 40 layers have a window, and each step reads just 2,048 tokens from it, however full it is; only the search for them grows ([model card](https://huggingface.co/Qwen/Qwen4-35B-A3B), [paper](https://arxiv.org/abs/2608.30320)).
- **More than 256K fits, but the answers are doubtful.** The model is made for 1,048,576 tokens. Its larger sibling with the same attention falls from 93 to 41 points at 512K when it must tell eight similar facts apart (same paper, table 3). Use 512K on the RTX 3060 only to look up single facts.
- **Leave alone:** `turbo2` (as large as `q4`), `turbo4` (reads 25 % slower than `q4`, [#222](https://github.com/RustingStudio/RustingStrata/issues/222)), and `STRATA_KV_GROW_MOE=1` in long chats (writes 14-15 % slower at 128K on an RTX 3060, [#400](https://github.com/RustingStudio/RustingStrata/pull/400)).

###### Reading long prompts

What slows a prompt changes with its length. In pieces of 512 tokens 78-82 % of the time goes into copying experts to the card ([measured with llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/31450)). In larger pieces the card's own computing is the limit, and far into a long prompt the attention.

- **Larger pieces first.** An RTX 2060 read 855 instead of 542 tok/s with pieces of 4,096 instead of 1,024 tokens ([sweep](https://github.com/x-Pepsy/RustingStrata/commit/8fa4b9b2), 4-bit file). Our launcher allows 4,096 on an RTX and 2,048 on a GTX 1660.
- **`STRATA_CUDA_QSA_GATHER=65536`:** from token 65,536 on, the attention loads only the parts of the window that it has picked. A second owner of an RTX 3060 measured 15 % more at 194K. Switched on from the first token it costs 3 to 18 % on prompts up to 64K. On a GTX 1660 we expect 5 to 11 % at 128K, not more, because that card slows down less with the length.
- **RTX 2060:** the search and the reading of the picked parts on tensor cores, from the fork in the table above, are now our patch 32.
- **With 32 GB of RAM:** `--set STRATA_MLOCK_EXPERTS=1` read 937 instead of 656 tok/s on an RTX 3060 ([#380](https://github.com/RustingStudio/RustingStrata/issues/380), 32K prompt). It needs the size of the file plus 4 GB free, about 21.5 GB for ours, so it does nothing with 16 GB.

###### Writing

- **One draft per step.** On a GTX 1660 SUPER it wrote 54.1 instead of 46.8 tok/s in a short chat and 48.6 instead of 45.4 behind 28,000 tokens ([#321](https://github.com/RustingStudio/RustingStrata/pull/321), 32K window). On a GTX 1660 with our file at 256K it brought 0 to 9 % ([#23](https://github.com/BenediktChlopik/bun-engine/issues/23)).
- **Two drafts only on the RTX 3060, and only after a test.** A data-centre card held to 12 GB gained 31 % with one and 42 % with two ([#592](https://github.com/RustingStudio/RustingStrata/pull/592)). The developers' own RTX 3060 fell from 61 to 37 tok/s with the second one, with an older model file ([docs](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/BENCHMARKS.md)).
- <a id="strata-for-the-3060"></a>**What Strata does on an RTX 3060, and what we took** (its source and notes at `464a7bd`, read on 29 December; the figures are its authors', with this model or its larger sibling):

  | in Strata | its figures on an RTX 3060 | in RustingStrata |
  |---|---|---|
  | up to 3 drafts, the next only while the last was 50 % sure | this model: 61 tok/s without, 71 with its small draft layer, 86 with the large one; 4 drafts only 69 | **new, patch 40:** `rusting tune` (also `--quick`) tries it and keeps it if this card writes faster with it; by hand `rusting run --draft-min-p 0.5`. Until now more than one draft was rare: only after 11 hits in 12 steps |
  | the CPU helps to read short prompts (below 1,024 tokens) | 28 % less time at 512 tokens, 20 to 26 % at 1,000 | there: `--prefill-cpu`, on by itself |
  | experts on the card preferred (`STRATA_ROUTE_PRIOR=1.5`) | stories +15 %, code +37 %, but 4.5 instead of 5.6 of 10 agent tasks solved | there, off: `--set STRATA_ROUTE_NEAR=1.5`. For chats, not for a coding agent |
  | weak missing experts left out | +10 to 24 % writing; off since its version 0.2.17, because answers change | there, off: `--tail-skip 6` |
  | the card computes a part of the missing experts from RAM | +30 % once that part fell from 55 to 20 % | there as `--host-share`, but only with the whole file in locked RAM (`--arena`), and slower in every measurement of its authors. Not taken |
  | a set of kernels for RTX 30 | +10 % together, most of them 0 to 3 % each | not taken: they hang on Strata's own data layout. `STRATA_HC_FUSE` (patch 30) goes the same way |
  | our three Strata patches for RTX 30 (01 to 03) | none measured on an RTX 3060 | not taken: 01 does nothing for 3-bit files, 03 was only measured on an RTX 3090 |

  **Nothing of this is measured in RustingStrata,** and patch 40 is compiled and unit-tested, but never ran on a card. One draft stays the default until somebody has measured it.
- **Test drafts at your usual temperature.** Those runs always took the most likely word, and then more drafts are right.
- **Room on the card.** 256 instead of 512 MB kept free took a GTX 1660 SUPER from 50.1 to 54.1 tok/s ([#656](https://github.com/RustingStudio/RustingStrata/issues/656)); `rusting tune` tries it. A desktop on the card takes 0.3 to 1 GB, room for 220 to 720 experts: use another output for the monitor, or no desktop.
- **Code.** An engine that stops drafting when it is unsure wrote 119 instead of 69 tok/s on an RTX 3060, and 93 instead of 72 in chats ([field reports](https://github.com/iamwavecut/ninfer-all/blob/master/docs/performance/field-reports.md)). `--specfit` does the same here. Nobody has run it.
- **Clock.** 35 to 37 % more core clock on a GTX 1660 SUPER gave 8 to 16 % more writing ([#321](https://github.com/RustingStudio/RustingStrata/pull/321); the engine's version changed too). No measurement was found for memory clock, driver version or Resizable BAR on these cards.
- <a id="rusting-dflash"></a>**DFlash2 instead of MTP: new, `--dflash`, off unless you or the tuner turn it on.** A small model of its own guesses up to 7 tokens at once, and the big one checks them.

  ```bash
  bin/bun-engine download dflash2                    # 431 MB, once
  bin/bun-engine rusting tune                        # compares it with MTP on your card, keeps the faster one
  bin/bun-engine rusting run --dflash                # or by hand; --dflash --mtp 3: at most three guesses
  ```

  | Who measured | Where | MTP | DFlash2 |
  |---|---|---:|---:|
  | [ai-muninn](https://ai-muninn.com/en/blog/dgx-spark-qwen4-35b-a3b-vllm-dflash2), vLLM on a DGX Spark, **whole model in fast memory**, 2 MTP drafts | code | 111.2 tok/s | **171.8** |
  | | English prose | 83.5 | 83.4 |
  | | news | 88.2 | **95.3** |
  | [#456](https://github.com/RustingStudio/RustingStrata/issues/456), RustingStrata 1.8.4 on an RTX 3060, **experts on the CPU** | chat | **66 to 70** | 24 to 53 |

  - **Why it can lose here:** every guess that is checked needs its own experts, and five in six of those are on the CPU. On the DGX Spark that costs next to nothing. So how many it guesses follows its hits
    (`STRATA_DFLASH_GATE=1`), and it pauses when even one is wrong.
  - **Found and fixed on 29 December:** the engine kept this small model's memory for the whole 256K window, though it looks back at 2,048 tokens. Beside a file of 0.4 GB that took another 0.7 GB of the card (window in 8 bits).
    Now it keeps 2,048 tokens ([patch 46](RUSTING_PATCHES.md)). What is on a GTX 1660 with 6 GB then, at 256K (simulated with the real shapes):

    | | experts on the card |
    |---|---:|
    | one MTP draft, the default | 1,706 |
    | DFlash2 before patch 46 | 698 |
    | **DFlash2 now** | **1,200** |

    It still costs about 500 experts against MTP: its file and its buffers.
  - The 2,048 are from the description of the original model; the file itself we could not open here. If it looks back further, its guesses get a little worse, the text does not. To compare: `--set STRATA_DFLASH_WINDOW=8192`.
  - The drafts are checked, so the answers stay the same. One chat on one card, not with `--parallel`, `--rpc` or `--split`. **No speed measured by us.**

###### With 16 GB of RAM

- **The RAM runs out before the card.** On a 6 GB card about 11 GB of experts stay in RAM. By our count a full window then leaves 0.1 GB free in 8 bits and 1.4 GB in 4 bits. That is why the launcher takes 4 bits there.
- **See whether the SSD helps out:** run `vmstat 1` while the model writes. If the column `bi` stays high, experts come from the SSD, and a smaller file is the next step:
  `bin/bun-engine download UD-IQ2_S` (ask first), then `QUANT_NAME=UD-IQ2_S bin/bun-engine start rusting`. It has 14.0 instead of 17.2 GB and strays about 1.7 times as far from the original, with 94.7 instead of 94.8 % in Unsloth's own tasks ([copy of the table](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks)).
- **Leave off:** `--arena` and `STRATA_MLOCK_EXPERTS` (they want the whole file in RAM), `STRATA_NO_PAGEOUT`, and `--host-share` (17-27 instead of 72-79 tok/s on two cards, [#468](https://github.com/RustingStudio/RustingStrata/issues/468)).

###### Several users on one card

- **6 GB: let them wait in line.** Nobody has measured chats that share a step on such a card. On an RTX 3060 that held 22 % of the experts, two chats together wrote 62-66 tok/s, and a single one with a draft wrote 61 ([hosting](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/HOSTING.md), [benchmarks](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/BENCHMARKS.md)).
  Strata makes them wait on a 6 GB laptop card and wrote 38, 45 and 46 tok/s in total with 1, 2 and 4 requests ([#11881](https://github.com/Niko1221/strata/issues/11881)).
- **RTX 3060: four at once.** They wrote 73-79 tok/s in total, 1.2 to 1.3 times the line. Eight gained nothing more. 1.9.1 has no drafts with `--parallel`; our patch 33 adds them for a chat that writes alone.
- **Reading an old chat again costs far more.** Four agents in turn on a GTX 1660 SUPER spent 2 h 13 min of 2 h 47 min on it. A chat of 137,000 tokens took 460 s after it had been dropped, and 21-24 s from RAM ([#565](https://github.com/RustingStudio/RustingStrata/issues/565)). 1.9.1 repairs one cause: chats with the same system prompt pushed each other out.
- **`--cache-ram`:** 2 GB hold about 197,000 tokens in 8 bits or 373,000 in 4 bits, for all chats put aside together. 1.9.1 stores a chat and its last reply twice and so holds half of that; our patch 31 stores them once.
- **One key for all who trust each other:** the engine then reads a common system prompt only once. With keys of their own everybody's is read anew ([roadmap](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/ROADMAP.md)).

###### Preserved thinking

Qwen4 is made to see its earlier thinking again: `preserve_thinking` is on in its template. The thinking then belongs to every later prompt of the chat, and a good server does not read it anew each time. What the next turn reads of the last reply:

| Your program | RustingStrata 1.9.1 | with our [patch 34](RUSTING_PATCHES.md) |
|---|---|---|
| sends the thinking back (`reasoning_content`) | nothing, if every token comes out as the model wrote it, else the whole reply | nothing |
| speaks the Messages API, as Claude Code does, and the reply was a tool call with several arguments (an edit, a new file) | **the whole reply:** thinking, text and the new file, because the arguments come back sorted by name and not as the model wrote them | **nothing** |
| leaves the thinking out | the answer. The model no longer sees its thinking | the same; with `--keep-thinking` nothing, and the model sees its thinking |
| leaves it out only from your next message on, or asks for `preserve_thinking: false` | everything since your last message, or more | the same, but [while you read the answer](#dropped-thinking) (patch 44) |

- **What that saves:** 10,000 tokens take about 29 seconds to read on a GTX 1660, 12 on an RTX 2060 and 10 on an RTX 3060, calculated from the speeds in this README. Now the next turn only reads your new message.
- **`start rusting` does it by itself.** `bin/bun-engine start rusting --keep-thinking` also gives back thinking that your program leaves out. It fills the window faster, and stops when less than an eighth of it is free.
- **Check:** `bin/bun-engine logs rusting` says for every request `prompt=... tok (... cached)`. Only your new message should be missing in the second number.
- **After a restart** of the server a chat is read once anew, unless it [stays on the SSD](#chats-on-the-ssd).
- **The thinking itself does not get faster by this.** To keep it short: `"reasoning_effort": "low"` in a request, or for all of them `start rusting -- --reasoning-effort low` or `-- --thinking-budget 4096`. Answers to hard questions can get worse.
- Counted with a tiny model on a simulated card, never run on a real one.

<a id="dropped-thinking"></a>**When the thinking leaves the chat: the pause of minutes.** With `preserve_thinking: false` (in Strata a setting of its chat page, which then also counts for other programs), or with a program that does not send
the thinking back, your next message takes the thinking of the whole turn before it out of the chat at once. The cached state still holds it, so everything behind the first of that thinking is read again while you wait:
[2 to 11 minutes](#gtx-1660-server-day) in a user's log of Strata. Two ways out:

- **Keep the thinking.** It is Qwen4's and RustingStrata's default, and then nothing is read again. In Strata: turn `preserve_thinking` on again. It costs room in the window.
- **Let it go without the pause:** `bin/bun-engine start rusting --drop-thinking`. With [patch 44](RUSTING_PATCHES.md) RustingStrata keeps the state where your message ended (about 66 MB of RAM), and once the answer is
  written and nothing was asked for a second, it already reads the shorter chat. Your next message ends that behind the piece being read (some seconds), and what was read stays. `start rusting` sets this in any case for
  Qwen4 (`STRATA_READ_AHEAD=1`), since a program can leave the thinking out by itself. From a pause that is too short you still gain what was read in it. `bin/bun-engine logs rusting` says `read ahead: ...`.

**What it costs:** the card works while you read the answer, for nothing if you never write again. The model no longer knows its earlier thinking: agents got worse by that in some tests, chats hardly
([papers and code, in German](<reports/Erhaltenes Denken ohne Neulesen.md>)). Never run on a real card. Not with `--rpc` or pictures.

###### Chats on the SSD

After a restart, after another model in the pool, or when the RAM had no room for a chat, RustingStrata 1.9.1 reads the whole chat again. With our [patch 37](RUSTING_PATCHES.md) it loads what it has read before from the SSD, and reads only what is new:

```bash
bin/bun-engine rusting build                 # once, after the update
bin/bun-engine start rusting --shelf 8       # up to 8 GB in runs/rusting/shelf. check: "shelf   : what was read stays in ..."
export RUSTING_SHELF=8                       # or for every start, also of the pool
```

| Known text | read again on a GTX 1660 | from the SSD |
|---|---:|---:|
| system prompt and tools of a coding agent, 20,000 tokens | 1 to 2 minutes | under 1 s |
| chat of 30,000 tokens | 1.5 to 3 minutes | about 1 s |
| chat of 160,000 tokens | 7 to 17 minutes | 1 to 4 s |

**Calculated, not measured:** 154 to 366 tok/s ([measured by a user](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)), a window in 8 bits (10.4 KB a token, half of that in 4 bits) and 66 MB of state, SSDs with 0.5 to 2 GB a second.

- **New text is not read faster by this.** How fast it is read depends on the size of the pieces, on free RAM and on the card; `rusting tune` tries the settings for it and says at the end which part takes the time.
- **A new chat** with the same system prompt starts behind that prompt, also after a restart. If your program writes the time or another changing word at the start of it, everything behind that word is read anew.
- **What is written:** the window in blocks of 1,024 tokens, each once, and the 66 MB of state when 4,096 tokens are new and at the end. If the PC goes off without a stop, up to 4,096 tokens and the last reply are read again.
- **Room:** what you did not use for longest goes first, and 10 GB of the disk stay free. Another model file, `--kv` or LoRA starts its own shelf. You can delete the folder while the server is stopped.
- **The chats lie there unencrypted,** readable for your user. That is one reason why it is off unless you ask for it.
- **Check:** `bin/bun-engine logs rusting` says `shelf: 29800 of 30100 tokens from the SSD in 0.6 s`.
- Not for chats with pictures, not for one model on two PCs, and `measure` leaves it off. A full `rusting tune` tries it once at the end, in a folder of its own, and says how long a chat took after a restart.
- **The files and the replies' tokens are tested by themselves (17 tests); built into the engine it has only been compiled, never run.** First try it with a chat that you can check: ask something about its start after a restart.

###### Replies that go in circles

A model in 3 bits sometimes does not stop: it writes the same lines until the token limit, or a coding agent reads the same file again and again. RustingStrata 1.9.1 has penalties and a thinking budget, but does not notice
a loop. Our [patch 43](RUSTING_PATCHES.md) does. The rules come from papers ([report, in German](<reports/Anti Loop Papers für Inference Engines.md>)); **it is compiled and tested without a model (its rules, and the loop that writes a reply with a scripted model), but it never ran on a card, and no paper measured Qwen4 in IQ3_XXS.**

| What goes in circles | How it is noticed | With `--loop-guard act` |
|---|---|---|
| the thinking repeats itself | one block 4 times back to back over 256 tokens, or 90 % of the last 2,048 tokens as before (also a loop with a counter in it) | the thinking is closed, the answer follows |
| the answer repeats itself | the same over 1,024 tokens, or 95 % of the last 8,192 | the answer ends as at its token limit (`length`) |
| a tool call repeats itself inside, such as a file full of zeros | only word for word, over 4,096 tokens | ends too |
| the agent makes the same call for the same result, 3 times since your last message and without a change in between | from the chat that the program sends | that call cannot be ended once more in this reply: the model adds an argument (another part of the file) or does something else. At most 3 times, and such a reply is written without drafts |
| the thinking turns in other words | words of doubt ("wait", "maybe") and how unsure the model is | nothing: no cheap rule is proven. `--thinking-budget` is the brake |

```bash
bin/bun-engine start rusting                        # counts loops, changes no answer (log)
bin/bun-engine logs --day                           # after a day: the lines "circles  :" and "thinking :"
bin/bun-engine start rusting --loop-guard act       # does something about them
bin/bun-engine start rusting --loop-guard redraw    # looping thinking first starts again with another seed; the second loop is closed
```

- **Count first.** If one reply in fifty really loops, a rule that is wrong once in a hundred is wrong at every third alarm. `log` shows on your own chats whether it is right.
- **`redraw` throws the thinking away,** up to all that was written so far, and writes it again. It brought 104 instead of 89 of 130 coding tasks with a model cut down hard ([2611.20419](https://arxiv.org/abs/2611.20419)), at the price of
  time. A program that reads along sees both tries, and its next turn reads that reply again.
- **For one request:** `"loop_guard": "act"` (or `"redraw"`, `"log"`, `false`, or a number: act, and an answer may repeat itself over so many tokens). `timings.loop_guard` in the answer says what was found and done.
- **`--count-term 1`** (`"count_multiplier": 1`): a penalty against loops of short lines, as in lists and JSON, which DRY lets through. Alone it cost next to no accuracy in the paper ([2610.24715](https://arxiv.org/html/2610.24715)); DRY cost a small
  thinking model 14 points in maths. How strong it was there we did not find: 1 is a guess, so it is off.
- **Not noticed:** waiting for something (`sleep`, `status`) is no loop on purpose. A program that shortens old tool results hides its repeats. Muse and DeepSeek have no guard.
- Off: `start rusting --loop-guard off`.

###### A program hangs up

You close the chat window, or a coding agent gives up after some minutes and asks again. RustingStrata 1.9.1 keeps the lost request in the queue until its turn, and a prompt that is being read is read to its end for nobody. With our [patch 39](RUSTING_PATCHES.md):

| The lost request | 1.9.1 | now |
|---|---|---|
| waits in the queue | stays until its turn | is out within half a second |
| its prompt is being read, 30,000 tokens on a GTX 1660 | the next chat waits up to 3 minutes | at most one piece: 2,048 tokens, 6 to 13 seconds |
| comes again with the same prompt | reads only what is new | the same: what was read before the hang-up stays |

**Calculated, not measured,** from 154 to 366 tok/s. An RTX 2060 reads up to 4,096 tokens in one piece, about 15 seconds.

- **`start rusting` does it by itself,** once you have run `bin/bun-engine rusting build` after the update. Off: `start rusting --set STRATA_DROP_GONE=0`.
- **A PC that is switched off or loses its network** counts as gone after two minutes. A phone that sleeps longer than that loses its answer.
- **The pool and `serve`** pass a hang-up on, also before the first word of an answer. Before, they kept the connection to the engine open.
- **Check:** `bin/bun-engine logs rusting` says `the client left after 4 s in the queue` or `the client left: 12288 of 30000 prompt tokens read`.
- **Still read to the end:** prompts with pictures, Muse and DeepSeek, one model on two cards or two PCs. Waiting requests leave the queue there too.
- Tried with a tiny model on a simulated card, never on a real one: the other chats get the same answers as if nobody had hung up.

<a id="agents-in-circles"></a>
###### An agent goes in circles

A coding agent sometimes calls the same tool again and again and gets the same answer each time. That costs minutes on a small card and brings nothing. The server now notices it by itself
([patch 45](RUSTING_PATCHES.md), after [a paper on finding such cycles](https://arxiv.org/abs/2511.10650)): the same calls, with the same arguments and results that say the same, three times in a row.

**Two rules look at tool calls,** both only tell unless you ask for more:

| | [`--loop-guard`](#replies-that-go-in-circles) (patch 43) | `--cycles` (patch 45) |
|---|---|---|
| sees | one call that comes back with **exactly** the same result, not after a change and not while something is waited for | also circles of **several** calls (test, read, test, read), and results that are only **alike** (another time stamp) |
| can do | refuse the call while the model writes it | tell the model why, or end the agent's turn |
| false alarms | fewer, by its stricter rule | more to be expected; nobody has counted either |

| `start rusting ...` | What happens |
|---|---|
| nothing, or `--cycles report` | a line in the log (`bin/bun-engine logs rusting`), `cycle` in the reply's timings, a count in `GET /api/stats`. **No answer changes** |
| `--cycles note` | the model is told, too: a sentence behind the last tool result |
| `--cycles end` | also: after twice as many rounds the server answers "I stopped here ..." itself, and the agent stops |
| `--cycles off` | nobody looks |

- **First structure, then meaning,** as in the paper. Its authors labelled 1,575 runs of an agent, 57 of them with cycles. Comparing texts alone found them badly (F1 0.28), the structure of the calls better (0.45), both together best (0.72).
- **Ours is different in two ways:** it looks while the agent runs, not afterwards, and it compares words and pairs of words instead of asking a second model. So it needs no memory on the card, but does not notice when the same thing is said in other words.
- **It can be wrong.** In the paper about four in ten alarms were false (precision 0.62), and for ours nobody has counted. Who polls a running job on purpose does the same call often, too. That is why it only reports unless you ask for more.
- **Set by hand:** `--set STRATA_CYCLES=2,5,0.9` = tell the model, after 5 rounds, steps at least 90 % alike.
- Tried with a made-up agent and a tiny model on a simulated card: on `report` the replies are the same as without. Never with a real agent.

###### Early exit, router, reading ahead: what works without training

Three ideas from papers, each in the form that needs no training (29 December 2026). **None has run on a card or with the real engine; no speed is promised.**

| Idea | What is built | Switch | Answers |
|---|---|---|---|
| **Early exit.** Easy words do not need every layer | the model drafts by itself without its middle layers and with only the experts on the card; the check afterwards runs every layer ([SWIFT](https://arxiv.org/abs/2410.06916), [CLaSp](https://arxiv.org/abs/2505.24196); on Llama up to 1.7 times) | `rusting run --draft-skip 20-35` (patch 42), in place of the draft head | same |
| **A router that knows the card** | experts on the card are preferred only for the weaker places; the model's two strongest choices stay, wherever they lie ([cache prior](https://arxiv.org/abs/2412.00099)) | `--set STRATA_ROUTE_NEAR=1.5,2` (patch 42) | change |
| **Reading while a tool runs** | a small server in front of the engine lets it read the tool's result before the program sends it ([Sleep-time Compute](https://arxiv.org/abs/2504.13171), [PASTE](https://arxiv.org/abs/2603.18897)) | `rusting ahead` | same |

- **Leaving at half the layers is not possible with Qwen4:** a layer in the middle can only be read as words after training for it ([LayerSkip](https://arxiv.org/abs/2404.16710)), and no such Qwen4 was found. So the middle is
  skipped and the end stays. Qwen4's own draft head may well be faster; `rusting tune` compares both and keeps a range only where it writes faster.
- **The router** changes answers, so `rusting tune` only tells what it would give.

```bash
bin/bun-engine start rusting                                      # the engine, port 8080
bin/bun-engine rusting ahead --port 8090 --files ~/project        # point the coding agent at http://127.0.0.1:8090/v1
curl -s http://127.0.0.1:8090/ahead                               # guesses right and wrong, seconds to the first word after each
```

Without `--port` it takes 8081, which `embed` uses too: the two do not run together that way. `rusting ahead` guesses only two things: a file inside `--files`, shown the way the program showed two files before, and a tool that has so far answered the same when asked the same. A request of the program ends the reading at once.
A wrong guess is not free: the engine may have to read a part of the chat again. With fewer than half of the last 8 guesses right it pauses for 20 tool calls. Only `/v1/chat/completions`; the Messages API passes through unread.
It helps only where the tool or the program takes longer than a moment; a file that is read within milliseconds leaves nothing to gain.

###### What we built from it

None of it (patches 30 to 33) has run on a real card; how it was checked is in [RUSTING_PATCHES.md](RUSTING_PATCHES.md#what-was-checked).

| Change | Cards | What it could bring | How it is used |
|---|---|---|---|
| Each card starts with the settings of the table; the tuner also measures behind 120,000 tokens | all, most on the RTX 3060 | +39 % writing at 256K, measured by one owner for the 8 bits alone | by itself |
| [One address for two PCs](#rusting-two-pcs) | laptop and server | two chats at once, about the sum of both cards | `pool add ... --url`, `pool add both --among` |
| [One model on two PCs](#qwen4-as-one-model-on-two-pcs) | laptop and server | half the model in each PC's RAM; both cards read a prompt together, and write together for two chats | `cluster --rusting` (patches 29, 35, 36) |
| What was read stays: the reply with `--parallel`, the start of the last two turns, one copy of a chat put aside | all | up to several minutes less for a chat that would be read again | by itself (patch 31) |
| Two faster kernels that 1.9.1 uses on AMD cards only | all | +2 to +5 % writing, estimated | the first by itself, the second if the tuner finds it faster (patch 30) |
| Drafts on a `--parallel` server while a single chat writes | RTX 3060 | what one draft brings a single chat | by itself with several users; on 6 GB `--mtp 1` (patch 33) |
| Search of the window on tensor cores | RTX 2060 | a part of 940 → 2,071 tok/s at 262K | if the tuner finds it faster (patch 32) |
| SpecFit really chooses the number of drafts | all, most on the RTX 3060 | in another engine +73 % on code over no drafts | `--specfit`, tried by the tuner |

**Not built:** a fixed set of the most used experts in RAM ([idea](https://github.com/vecszn/polystrata/blob/87afe1f70f117a9c64854f31dcf02edc441970ec/docs/BACKENDS.md)). It only helps while the SSD is busy, needs a higher memory-lock limit from the administrator, and Linux already keeps what is used often.

###### Open questions

<details>
<summary>Where the sources disagree, and what nobody has measured</summary>

**The sources disagree on:**

- **Two drafts on 12 GB:** +42 % on the data-centre card, a loss of 35 % on the developers' RTX 3060. The loss was measured before the model got its new draft layer on 7 December.
- **More experts on the RTX 3060:** one owner saw no gain beyond a quarter of them. The data-centre card wrote 25 % faster without drafts when it had 12 instead of 8 GB.
- **A window in 4 bits:** it strays twice as far as 8 bits do, yet small tests found no more wrong answers. The vLLM project says the model was trained for such a window ([source](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)); Qwen's own page does not mention it.
- **Smaller files:** the makers of GSQ-RCO IQ3_XXS see no loss against the original ([source](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)). A competitor's test puts it level with the smaller UD-IQ2_S ([source](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF)).

**Nobody has measured:**

- RustingStrata on a 12 GB card in a PC with 16 GB of RAM, or version 1.9 on any RTX 3060
- our file with a 256K window on an RTX 2060 in any engine, or on an RTX 3060 in RustingStrata
- the gather switch on a GTX 16 or RTX 20 card, or with the window in RAM
- several chats that share a step on a 6 GB card
- drafts at a normal temperature on these three cards, in RustingStrata

Of the 15 claims that the report rests on, one agent went back to every source: seven held, seven needed a correction (mostly a condition that had been dropped), and one is contested (two drafts on the RTX 3060). Reddit could not be opened.

</details>

<a id="rusting-two-pcs"></a>**An RTX 2060 in a laptop and a GTX 1660 in a server, 16 GB of RAM each: one server on each PC, one address for both** ([with an RTX 3060 as the third](#rusting-three-pcs))**.** Two chats then write at the same time, each with its own card, drafts and 256K window; together that is about the sum of both cards.

```bash
# laptop: open it to the network (trusted LAN only: no key, no encryption). Charger plugged in, cable instead of Wi-Fi if you can
Q4_HOST=0.0.0.0 bin/bun-engine start rusting

# server: its own Qwen4, the laptop's, and one name for both
bin/bun-engine pool add qwen --no-wait
bin/bun-engine pool add laptop --url http://192.168.1.20:8080      # the laptop's address
bin/bun-engine pool add both --among laptop,qwen                   # the laptop first, it is the faster one
bin/bun-engine start pool                                          # check: "ready   : laptop" in "bin/bun-engine logs pool"
curl http://127.0.0.1:8000/v1/models                               # check: qwen, laptop, both
```

- In a request `"model": "both"` goes to the PC that has already read the chat, else to a free one; a long chat waits for its PC rather than being read anew. If the laptop sleeps, the server answers alone, and the laptop is used again within 5 seconds after it is back.
  `"model": "laptop"` or `"qwen"` names one of them.
- **RAM:** by our count each PC has just enough with a window in 4 bits (about 14.1 of 15.5 GB behind a full window). A desktop on the laptop takes 1 to 2 GB more; then experts come from the SSD now and then.
- **If somebody plays on the laptop,** use [`start share`](#the-gaming-pc-helps-while-nobody-plays) there and `pool remote qwen ADDRESS` here instead: the model then leaves the card for a game, and the server's own card goes on.
- **One model over both PCs** is the other way: [next section](#qwen4-as-one-model-on-two-pcs). Each PC then holds only its part of the model, both cards read every prompt together, and with two chats both
  write all the time. 1.9.1 refuses it for Qwen4 ([RPC.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/RPC.md)); [our patches 29, 35 and 36](patches/rustingstrata/README.md) build it.
- Tested with stand-in servers only, never on two PCs.

<a id="rusting-three-pcs"></a>**An RTX 3060 in a third PC beside them.** The server with the GTX 1660 keeps the pool. All three run the same Qwen4 on RustingStrata.

```bash
# PC with the RTX 3060, if somebody plays on it: the model leaves the card for a game
bin/bun-engine users add server                                # prints a key
Q4_HOST=192.168.1.30 bin/bun-engine start share                # this PC's own address; check: "ready   :"
# ... or, if nobody plays there: Q4_HOST=0.0.0.0 bin/bun-engine start rusting     (port 8080, no key)

# server, after the steps for two PCs above
bin/bun-engine pool add gaming --url http://192.168.1.30:8100 --key KEY     # without share: http://192.168.1.30:8080 and no --key
bin/bun-engine pool add all --among gaming,laptop,qwen                      # the fastest first
bin/bun-engine pool reload                                                  # check: "bin/bun-engine pool" shows all of them
```

- **`"model": "all"`** goes to the card that will be done first by our estimate: what it still has to read of the chat, the replies that already run there, and how fast it reads and writes. The pool
  measures that on its own streamed answers. At the start all count as equal and the order of the list decides; after a few answers the RTX 3060 gets most chats, sometimes a second one while it still writes the first.
  The measured speeds are kept for the next start.
- **A game on the 3060:** a new request goes to the laptop or the server instead. A streamed answer that the game (or the network) cuts off goes on at the next PC where it stopped, or starts there again if there
  was no text yet. Not in the middle of a tool call or of JSON output: then the client gets an error and has to ask again.
- The weighing and the handing over were checked without servers, with made-up answers; **never run with three PCs.**

##### Qwen4 as one model on two PCs

For a laptop with the RTX 2060 that has the model on its SSD, and a server with the GTX 1660 that starts everything. Both run RustingStrata with
[our patches 29, 35, 36, 38, 47 and 48](patches/rustingstrata/README.md): the server computes the first layers, the laptop the rest, the n-gram table and the output.
**Checked with a tiny Qwen4 on one PC only** (a simulated GTX 1660, the same bits as two cards in one PC): never with the real model, on a card or between two PCs.
**No tok/s is measured.**

```bash
# both PCs: the same commit of this repository
git pull && git submodule update --init third_party/rustingstrata
nix-shell shell-rusting.nix                   # NixOS only; brings Rust, the CUDA libraries, ssh and sshfs
bin/bun-engine rusting build                  # on one of the two is enough, the other gets it at the start. Check: a line starting with "built   :"

# laptop, once: the model (28 GB)
bin/bun-engine download UD-IQ3_XXS

# server: the laptop has to let it in without a password (check: "ssh me@laptop true" asks for nothing)
ssh-copy-id me@laptop                         # once; no key yet: ssh-keygen first
bin/bun-engine cluster --rusting me@laptop --dry-run      # shows the commands
bin/bun-engine cluster --rusting me@laptop                # check: "ready   : http://127.0.0.1:8080/v1". Ctrl-C stops both PCs
```

<a id="abliterated"></a>**Another file of the model: `--model abliterated`** (asked for by the owner on 29 December 2026). [SC117's abliterated Qwen4](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF) is a GSQ-RCO IQ3_XXS file of
15.5 GB, Apache 2.0, whose maker changed a part of the weights so that the model refuses less. It is fetched **on the laptop**, which has the room; the server stores nothing of it and reads the
weights of its own layers from the laptop once, as above.

```bash
# server: all three typed here
bin/bun-engine cluster --rusting me@laptop --model abliterated --download --dry-run   # shows what would run on which PC, and does nothing
bin/bun-engine cluster --rusting me@laptop --model abliterated --download             # asks, fetches on the laptop (15.5 GB, the n-gram table only if none is there), then starts both
bin/bun-engine cluster --rusting me@laptop --model abliterated                        # from then on. Check: "ready   : http://127.0.0.1:8080/v1"

# or on the laptop itself, and for one PC alone
bin/bun-engine download abliterated          # check: "checksum ok" and "ready   :"
bin/bun-engine start rusting --model abliterated
```

- **What is fetched:** the model's first file into `models/qwen4-abliterated` on the laptop, checked against the checksum of its maker's list. A file of this model needs the n-gram table beside it as its
  second file: the one of `download UD-IQ3_XXS` is linked if it is there (its maker names that table as usable), else Unsloth's table is fetched, 11.5 GB.
- **RAM:** the file is 1.7 GB smaller than UD-IQ3_XXS, and on two PCs each holds only the experts of its own layers. `abliterated-iq3s` (16.6 GB) and `abliterated-iq2s` (13.4 GB, 2 bits) are the maker's other two.
- **What its maker measured** ([his page](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF)): with the IQ3_S file 5 refusals in 40 test prompts, and 1 with high reasoning effort; in his reference with another file of the model 99 of 100 before the change and 10 after. For IQ3_XXS 9 of 10
  quality questions right, as many as the file it was made from. Nothing of it was measured here. It answers what the original would not: what you do with that is yours to answer for.
- **Drafts:** another abliterated GSQ-RCO file of this model [kept its draft head useful](https://github.com/nicoloproietti/qwen4-gtx1660) on RustingStrata 1.8.6 (99 % of drafts accepted on rewrites, 67-69 % on prose), so `--users 1` drafts as usual.
- **Never run here:** that RustingStrata 1.9.1 takes this file with Unsloth's table is read in the engine's code only, and `cluster --rusting` has not run on two PCs with any file. The first start will show it:
  the laptop's line `n-gram table:` and the server's `listening on`. Found while building this: the server could not open a model whose n-gram table is a link into another folder, which is how every
  `download UD-...` stores it; its mount of the laptop's folder now follows links.

| | what the two PCs do | against one PC |
|---|---|---|
| a prompt is read | both at the same time: while the laptop computes a piece of 512 tokens, the server computes the next | each has only its part of the layers to do; at best the two speeds add up |
| two or more chats write | both at the same time: the server computes the step of one half of the chats while the laptop computes the other's | at best twice what one chat gets here; no drafts |
| one chat writes (`--users 1`) | the server computes a guessed next token while the laptop computes the one before ([below](#one-chat-on-two-pcs)); after a wrong guess one after the other | calculated 42 tok/s, with the usual drafts 39, without both 33 |
| memory | each PC holds the experts and the window of its own layers only | about 5 GB of experts on the server and 9 GB on the laptop instead of 14 GB on each |

- **Which is for what:** [one server on each PC](#rusting-two-pcs) gives every chat its own card with drafts, and one PC goes on when the other is off; each PC then needs the whole model in its 16 GB.
  One model on both gives each chat both cards for reading, leaves room in RAM, and stops when one PC is gone. **Which is faster for your chats is not measured:** try both and compare the `timings` in the answers.
- **Chats:** `--users N` (2) at once, each with the whole window (`--ctx`, 262,144). With 2 or more no chat drafts, and a chat that writes alone goes through one PC after the other; `--users 1` is the faster choice for a
  single user. A next turn reads the last reply again, a few hundred tokens: the server cannot hold a second state for the laptop to fall back on, and a kept reply whose thoughts the next prompt leaves out would cost
  the whole chat. With a program that sends the thinking back, or with [`--keep-thinking`](#preserved-thinking), the reply fits and can stay: `cluster --rusting me@laptop -- --keep-thinking --set STRATA_RPC_HISTORY=0`. A chat that had to give its place to another is read again: there is no `--cache-ram` here.
- <a id="one-chat-on-two-pcs"></a>**One chat, both PCs busy** ([patch 38](RUSTING_PATCHES.md), `--users 1`): the tokens of a chat come one after the other, so one PC would always wait. Instead the draft head guesses the next token, and the
  server computes its layers for it while the laptop still computes the token before. Right: half of the next step is done already. Wrong: the server goes back by one token. The answers are those without drafts.
  By itself the engine measures this against the usual drafts and keeps the faster way (`-- --set STRATA_RPC_GUESS=1` forces it, `=0` switches it off). The 42, 39 and 33 tok/s are our calculation with 12 ms for the server's layers, 18 for the
  laptop's, 2 for a guess and 70 % right guesses. **It does not reach the sum of both cards (about 66)**: that would need every guess to be right. **Checked on a simulated card only** (the same bits as without guesses); no speed is measured.
- **Experts on the cards,** our simulation of the memory plan at 256K with two chats: 3,402 of 3,584 on the server (layers 0 to 13) and 2,048 of 6,656 on the laptop (layers 14 to 39 and the output), together 5,450 of 10,240.
  A 6 GB card that holds the whole model has 1,567 of them. [Why that counts](#how-much-of-the-model-lies-on-the-card); it says nothing about speed.
- **The layers** are divided by the speed of the two cards, 36 % for a GTX 1660 beside an RTX 2060; `--split 45,55` (server, laptop) sets them. If `nvidia-smi` shows one card waiting most of the time, give the other fewer;
  more layers on the server also put more of the laptop's experts on its card.
- **The window** is stored as `rusting run` does it for the smaller card and RAM: in RAM and in 4 bits, up to 0.4 GB on the server and 1.0 GB on the laptop for a chat that fills 256K. `--kv q8` on both is closer to the
  engine's 16 bits and takes twice that, which the divided model leaves free.
- **What it expects on the laptop:** an SSH server (NixOS: `services.openssh.enable = true;`), this repository in `~/bun-engine` (else `--repo DIR`), the model where its `rusting run` finds it (else `--dir DIR`).
  It must not go to sleep, and it should be plugged in.
- **Nothing big is stored on the server.** It mounts the laptop's model folder with `sshfs`, read-only, and reads its own layers once, about 5 GB; the first answer waits for that. `--copy DIR` reads a copy from the server's
  own SSD instead (a file that holds only the n-gram table is not needed there).
- **Wired Ethernet, not Wi-Fi:** a piece of 512 tokens is 16 MB on its way back.
- **Chats longer than the window:** `--endless` ([how, and what it costs](#endless-window)).
- <a id="pictures-on-two-pcs"></a>**Pictures** ([patch 48](RUSTING_PATCHES.md)): `bin/bun-engine download vision` on the PC with the model files, the laptop; it reads the picture and hands the server its rows. The start then finds the
  file by itself, `-- --vision off` leaves it out. A chat with a picture writes without drafts and without guesses, so slower than one with text alone. Checked on a simulated card with made-up pictures, **never with the real file or on two PCs.**
- **Not with it:** saving chats to files, `--boards`, `--loops`, `--fast`, drafts beside several chats (patch 33).
- **Security:** everything goes through SSH, both engines listen on 127.0.0.1 only. `Q4_HOST=0.0.0.0` before the command opens the API on the server to the network, without a key: trusted LAN only.
- **If a PC or the network fails,** everything stops with a message; start it again.
- By hand, without SSH: the engine's `rpc-worker` on one PC and `bin/bun-engine rusting run --rpc HOST:PORT` on the other; both need the same `--kv`. The connection is then not encrypted.

##### DeepSeek V4.1 Flash with RustingStrata

RustingStrata runs [DeepSeek V4.1 Flash](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) with a backend of its own: the card holds the experts that fit,
the others are read from the SSD when they are needed. [Our patch 26](patches/rustingstrata/README.md) adds the CUDA kernel for the 1-bit type of ISTA-DASLab's smallest build (IQ1_S).
**Never run on a card, and never with the real model.**

```bash
git submodule update --init third_party/rustingstrata
nix-shell shell-rusting.nix                   # NixOS only; brings Rust, the CUDA libraries and aria2
export DEEPSEEK_DIR=/big/ssd/deepseek         # only if models/ has no 214 GB free
bin/bun-engine download deepseek              # model 104 GB, Engram table 111 GB, ask first; checksums checked
bin/bun-engine rusting build                  # check: a line starting with "built   :"
bin/bun-engine rusting run --deepseek         # every card of the PC; --main N: one. Check: "ready   : http://127.0.0.1:8080/v1"
```

- **Expect 2-3.6 tok/s written and 0.5-2 tok/s read.** These are [the engine's own figures](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/BENCHMARKS.md#deepseek-v41-flash-iq2_xxs-249-gb) for an RTX 3060 12 GB,
  a Ryzen 5 7600X and 32 GB of RAM, with a larger file (IQ2_XXS, 249 GB). Nothing was measured by us. With less RAM more is read from the SSD.
- **The SSD** needs the 214 GB free, and it sets much of the speed.
- **On a GTX 1660 or RTX 2060 (6 GB) with 16 GB of RAM it was not tried.** The figures above are from 12 GB and 32 GB: expect less.
- **Use it from another PC:** `Q4_HOST=0.0.0.0 bin/bun-engine rusting run --deepseek` on this one, then `http://<its address>:8080/v1` on the other. No key, no encryption: trusted LAN only.
- **Decoding is greedy,** one chat at a time, without drafts, and only `/v1/chat/completions` (no `/v1/messages`). Tool calls are built in; its authors did not run them with the real model.
- **On two PCs** together: [next section](#deepseek-v41-flash-on-two-pcs).
- None of the patches for Qwen4 does anything here, and the speedups of the [Strata patches](patches/strata/README.md) add nothing: the engine reads prompts in int8 already, the rest is about Qwen4.

##### DeepSeek V4.1 Flash on two PCs

For a laptop with the RTX 2060 that has the files on its SSD, and a server with the GTX 1660 that starts it and answers. Both run RustingStrata with
[our patch 28](patches/rustingstrata/README.md): the server computes the first layers, the laptop the rest and the Engram table. **Checked with a tiny
model on one PC only** (two processes give the logits of one, bit for bit): never with the real model, on a card or between two PCs.

```bash
# both PCs: the same commit of this repository
git pull && git submodule update --init third_party/rustingstrata
nix-shell shell-rusting.nix                   # NixOS only; brings Rust, the CUDA libraries, aria2, ssh and sshfs
bin/bun-engine rusting build                  # check: a line starting with "built   :"

# laptop, once: the only place for the big files (214 GB)
bin/bun-engine download deepseek              # DEEPSEEK_DIR=/folder for another place

# server: the laptop has to let it in without a password (check: "ssh me@laptop true" asks for nothing)
ssh-copy-id me@laptop                         # once; no key yet: ssh-keygen first
bin/bun-engine cluster --deepseek me@laptop --dry-run      # shows the three commands
bin/bun-engine cluster --deepseek me@laptop                # check: "ready   : http://127.0.0.1:8080/v1". Ctrl-C stops both PCs
```

- **What it expects on the laptop:** an SSH server (NixOS: `services.openssh.enable = true;`), this repository in `~/bun-engine` (else `--repo DIR`), the model in its
  `models/deepseek` (else `--dir DIR`). It must not go to sleep, and it should be plugged in.
- **Nothing big is stored on the server.** It mounts the laptop's folder with `sshfs`, read-only, and reads only its own layers. An expert that is in neither its
  RAM nor its card crosses the network: about 0.1 GB/s on Gigabit Ethernet, against several GB/s from an SSD. So it takes only as many layers as fit there:
  with 16 GB of RAM and 6 GB on the card layers 0-7 of 40, about 21 GB. `--layers 2` gives it less, `--layers 14` or `20` more (the model
  can be cut before layer 1, 2, 8, 14 or 20 only).
- **Faster if the server has room:** `--copy DIR` reads the five model files (104 GB, without the Engram table) from the server's own SSD. Then `--layers 20` fits.
- **What to expect, an estimate from the engine's own figures above:** 1-3 tok/s written, 0.5-2 tok/s read, so a prompt of 1,000 tokens takes 8 to 30 minutes. One answer at
  a time; further requests wait. A follow-up question reads only what is new, but two chats in turn read everything again each time. The window is 32,768 tokens (`--ctx N`) and
  takes about 82 KB of RAM a token, four fifths of it on the laptop.
- **Whether two PCs are faster than the laptop alone is open.** They compute one after the other. What is gained is memory: more experts in RAM and on
  cards, less read from the SSD. Compare with `bin/bun-engine rusting run --deepseek` on the laptop.
- **Wired Ethernet, not Wi-Fi.** The first answer is slow, because the server's layers come over the network once.
- **Security:** everything goes through SSH, both engines listen on 127.0.0.1 only. `Q4_HOST=0.0.0.0` before the command opens the API on the server to the
  network, without a key: trusted LAN only.
- **If a PC or the network fails,** everything stops with a message; start it again.
- Without this command, by hand: the engine's `rpc-worker` and `--rpc`. Qwen4 is divided the same way with [`cluster --rusting`](#qwen4-as-one-model-on-two-pcs).

##### Faster on a GTX 1660 or RTX 2060: what others found

Searched on 27 December 2026: the engine's releases, issues and pull requests, its 191 forks (seven of them read closely) and users' reports.
**Every figure is its author's; none was repeated by us.** They come from different files, windows and versions, so do not add the gains up. Nobody has
published a comparison with our setup (UD-IQ3_XXS, 256K). All sources: [notes](research_notes/rustingstrata_turing/).

**1.9.1 alone is slower than 1.9.0.** On a GTX 1660 SUPER it wrote 53.6 tok/s, and 1.9.1 wrote 51.2; both read about 715 ([#656](https://github.com/RustingStudio/RustingStrata/issues/656), IQ4_XS
file, 16K window). 1.9.1 leaves room for fewer experts on the card (442 instead of 483). Our patch 02 is meant to undo that ([version](#rustingstrata-the-third-engine)).

**Settings that 1.9.0 and 1.9.1 have already:**

| Setting | What was measured | Card and file | In `rusting tune`? |
|---|---|---|---|
| `--kv-host all --chunk 2048`, window in 4 bits | writes 37.6 → 44.3, reads 315 → 311 (256K) | GTX 1660 SUPER held at 1,300 MHz, UD-IQ2_XXS ([docs](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)) | yes |
| `--mtp 1` | writes 51.2 → 59.6; almost nothing for gredo11dev with our file | the same ([#592](https://github.com/RustingStudio/RustingStrata/pull/592)) | yes |
| `--kv q4` instead of `q8` | writes 28.1 → 39.9 with pieces of 4096, reads the same (845, 858); answers can change | RTX 2060, UD-IQ4_XS, 128K ([sweep](https://github.com/x-Pepsy/RustingStrata/commit/8fa4b9b2)) | late, only told |
| `--chunk 1024` against `4096` | writes 50.5 against 44.8, reads 542 against 855 | the same sweep, `--kv q4`, 8 threads | yes |
| `--set STRATA_ADAPT_EVERY=4` | writes about 3 % faster | GTX 1660 SUPER, IQ2_S ([qwen4-gtx1660](https://github.com/nicoloproietti/qwen4-gtx1660)) | yes |
| `--set STRATA_COLD_KEEP=1 --set STRATA_NO_PAGEOUT=1`: experts stay in the file cache | no figure of their own, only with the first patch below. **With 16 GB of RAM leave `STRATA_NO_PAGEOUT` off:** what it switches off took the first prompt after a restart from 94 to 334 tok/s (RTX 3060, a larger model) | GTX 1650 | with 24 GB of RAM or more |
| `--set STRATA_GEMM_FMA=1`: prompts with integer math instead of tensor cores | nothing published; it can also be slower | RTX 2060 only; a GTX 1660 does this by itself | on an RTX 20, only told |

**Changes that 1.9.0 does not have.** Fitted to our 1.9.1 as [patches](patches/rustingstrata/README.md), each its own switch and off by default (our own five for 6 GB cards are [above](#rusting-patches)). **The figures are the authors'; ours never ran on a card:**

| Change | What its author measured | Same answers? | Here |
|---|---|---|---|
| [helton-godoy `3f899655`](https://github.com/helton-godoy/RustingStrata/commit/3f899655): reading ahead outside the worker threads, with the two file cache settings above | GTX 1650: writes 17-21 % faster | yes | `STRATA_CPU_PREFETCH=1` |
| [eiselems `e7a31c79`](https://github.com/eiselems/RustingStrata/commit/e7a31c79): the prompt buffer holds experts between prompts | RTX 3070, up to 120K: writes 6-10 % faster | yes | `STRATA_LEND_PREFILL=1` |
| [eiselems `9c9cfa1c`](https://github.com/eiselems/RustingStrata/commit/9c9cfa1c): fewer kernel starts, expert swaps later | RTX 3070: writes 5 % faster | intended | the late swaps: `STRATA_SWAP_DEFER=1`, `STRATA_PLE_WILLNEED=1`. The rest changes kernels; 1.9.1 has them in another form, but only for AMD cards: `STRATA_HC_FUSE=1` opens that for NVIDIA ([patch 30](patches/rustingstrata/README.md)) |
| [helton-godoy `4cfd12d8`](https://github.com/helton-godoy/RustingStrata/commit/4cfd12d8): small cache on the card for a window kept in RAM, our case at 256K | GTX 1650, toy model: writes 27.3 → 34.2 | yes, on a tiny model | `STRATA_KV_BLOCK_CACHE=64`, written anew: there it works with `--kv f16` only, and a full cache can give wrong cells |
| [st0rer `6cc03181`](https://github.com/st0rer/RustingStrata/commit/6cc03181): prompts on int8 tensor cores (RTX 2060 only) | no comparison | prompts are rounded as on a GTX 1660 | `STRATA_TURING_I8=1` |
| [marcomartini97](https://github.com/marcomartini97/RustingStrata) `33c50a62`, `6e4b2fe8`: a long window searched and read on tensor cores (RTX 2060 only) | RTX 2080 SUPER, 64 GB of RAM, together with other changes: reads 262,000 tokens at 2,071 instead of 940 | rounds a little differently | `STRATA_QSA_TC=1` |
| [initialed85 `11a7e05a`](https://github.com/initialed85/RustingStrata/commit/11a7e05a): drafts with `--parallel` | RX 9070 XT, one chat: writes 95-100 → 145-149; four chats slower than without drafts | yes | `STRATA_PARALLEL_DRAFTS=1`, only while a single chat writes |
| [upstream `85ba5282`](https://github.com/RustingStudio/RustingStrata/commit/85ba5282), new in 1.9.1: copies weights to the card with several threads | RTX 3060: first token after 8.9 instead of 10.3 s with another model; writing unchanged | yes | in 1.9.1 |

**What to leave alone:**

- [motchii709's fork](https://github.com/motchii709/RustingStrata) for a GTX 1650 advertises 44.4 tok/s. That drops experts (`--tail-skip 4`, answers change); without it a benchmark gave
  29.7 and real text 11.9. `rusting tune` tries `--tail-skip 6` and only tells what it gives.
- `STRATA_KV_GROW_MOE=1`: a [fork](https://github.com/st0rer/RustingStrata/commit/a2edc0f1) reports a crash of the card on this generation, and 1.9.0 has the same code there.
- Choosing experts because they are on the card already (`STRATA_ROUTE_NEAR`, tried by `rusting tune` and never kept): faster, but Strata itself [solved fewer tasks](https://github.com/Niko1221/strata/blob/main/docs/DETAILS.md) with it (4.5 instead of 5.6 of 10).

**A smaller file** is the other way: [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) has 14.0 instead of 17.2 GB of weights, so more of it fits.
Its makers report no loss. On an RTX 2060 with another engine it [wrote 47.6 tok/s](https://llm-bench.io/benchmarks/cmxoahozp032l01oxdyrosdip) (64K window). As published it takes about 56 GB of disk with its own n-gram table; by the source `--ple FILE` can name the 11.5 GB table of UD-IQ3_XXS instead (about 27 GB together, read in the code only). Not tried here.

##### Faster on a GTX 1660 or RTX 2060: what papers add

Searched on 27 December 2026 with four questions: drafting, expert offload, kernels and prompt reading, and what RustingStrata 1.9.0 lacks (read in its source).
**No paper measured a GTX 1660 or an RTX 2060** (one used a 6 GB card, a Tesla from 2011), so nothing below is a forecast, and the factors do not multiply.
**Settings come first,** `--chunk 2048` and `--mtp 1`; no paper beats them on paper. Report in German:
[RustingStrata schneller auf 1660 und 2060](<reports/RustingStrata schneller auf 1660 und 2060.md>); all sources: [notes](<research_notes/RustingStrata schneller auf 1660 und 2060/>).
★ = passages of the paper read, not only the abstract.

**Writing**

| Paper | Idea | What its authors measured | Same answers? | Here |
|---|---|---|---|---|
| [CCAMoE](https://arxiv.org/abs/2611.28550) ★ | drafts only with experts that are on the card already, and loads what the check will need meanwhile | RTX 3080 10 GB, PCIe 3.0: 1.34x over KTransformers (whole engines compared); at a 12 GB budget one draft was the best length. No code seen | yes | `STRATA_CACHE_DRAFT=2`, without the early loading. By our estimate hardly better than `--mtp 1` |
| [SpecFit](https://arxiv.org/abs/2610.15417) ★, [EVICT](https://arxiv.org/abs/2605.00342) | as many drafts as pay off, counting the extra experts | SpecFit: 21.6 % over the same drafter with 48 experts per layer in the cache, 29.2 % with 12; [its repository](https://github.com/Chlience/SpecFit) says real end-to-end speed is not shown | yes | `--specfit`: chains, not trees; drafts from the context too |
| [LuckySpec](https://arxiv.org/abs/2612.19204) ★, [AcceptMoE](https://arxiv.org/abs/2608.02989) ★ | while checking drafts, leave out weak experts, **only those not on the card** | Qwen4 in Strata on an L4, half of the experts cached: 58.3 tok/s plain, 84.2 with drafts, 89.7 with this; GSM8K stays at 96 %. Leaving out experts on the card too: 86 % | **no** | `STRATA_COPRUNE=1` |
| [S2-MoE](https://github.com/angerybob/S2-MoE) (a llama.cpp fork, MIT) | drafting made for offloaded experts | 1.2-2.9x on an RTX 4090 with offload | not checked | not built |

*Why drafts gain so little here:* a check needs the experts of all its tokens, for Qwen4 on average 16.9 different ones per layer with 2 drafts and 24.2 with 4, instead of 8 (LuckySpec).
RustingStrata picks the draft length by accepted tokens only; the extra experts are not counted. So 1 or 2 drafts, not more.

**Experts that do not fit, above all with 16 GB of RAM**

| Paper | Idea | What its authors measured | Same answers? | Here |
|---|---|---|---|---|
| [Expert Tiering](https://arxiv.org/abs/2612.15161) (Strata's own, on a DGX Spark), [SSD-LLaMA](https://arxiv.org/abs/2609.18110) | read missing experts from the SSD together, and compute the ones in RAM meanwhile | 24.1 → 27.9 tok/s for computing meanwhile; SSD-LLaMA 2.6x and 4.1x over the mapped file, 16 GB of RAM, RTX 5090, much larger models. RustingStrata 1.9.0 **already asks for a layer's missing experts together** ([source](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_worker.rs#L156-L160)); missing were the computing meanwhile and a reader outside the worker threads (fork `3f899655`, table above). So expect much less | yes | `STRATA_EXPERT_TIERING=1` |
| [CECAR](https://arxiv.org/abs/2611.20119) ★, [PSR](https://arxiv.org/abs/2610.34721) ★ | prefer experts that are loaded already | 2.8 → 12.5 tok/s with every miss from the SSD, 0.5 points lower; PSR on a Qwen with the same 256 experts: 1.25x | **no** | `STRATA_ROUTE_NEAR=1.5` |
| [Fewer Expert Transfers](https://arxiv.org/abs/2611.15842) ★ | give up the expert that was used least lately, older uses counting less | 14 % fewer copies than LRU. RustingStrata already does something like it | yes | not needed |
| [PSA](https://arxiv.org/abs/2612.40067) | keep the parts of the window on the card that the search picks again and again | see the fork `4cfd12d8` above | yes | `STRATA_KV_BLOCK_CACHE=64` |

Everything under "Here" is a [patch of ours](patches/rustingstrata/README.md): off by default, tried by `rusting tune`. On an RTX 2060 none of 19 to 24 brought a gain ([numbers](#rtx-2060-measured)). Not built: LiteTopK (a faster window search). The search
takes about 1 % of the time of a 22K prompt and perhaps 10 % at a full 256K (our estimate), and Qwen4 picks blocks of the window, which the paper's method is not made for.

**Reading prompts:** the better leads are in the engines, not in papers.

- **RTX 2060:** RustingStrata has integer kernels for prompts on a GTX 1660 (`dp4a`) and on RTX 30 and newer. An RTX 2060 gets fp16, although it has integer tensor cores
  (`m8n8k16`, used by Strata and llama.cpp). `--set STRATA_GEMM_FMA=1` gives it the GTX 1660's way, `--set STRATA_TURING_I8=1` our kernel for its tensor cores, after a fork (table above). Not compared on a card.
- **Both, at 256K:** each piece of a prompt copies the missing experts again, so `--chunk 512` may be the brake: 512 / 1024 / 2048 gave 618 / 894 / 1,120 tok/s on an RTX 3060 Laptop 6 GB
  ([#222](https://github.com/RustingStudio/RustingStrata/issues/222), IQ4_XS, 2K prompt). Bigger pieces take room from the experts: on a GTX 1660 SUPER 4096 read hardly faster than 2048 and wrote slower. `rusting tune` tries it.
- **RTX 2060 with Strata:** two switches for RTX 20 cards are not among its defaults: `--set STRATA_PREFILL_CPU_SHARE_MAX=6144 --set STRATA_PREFILL_CPU_SHARE_NT=32`. On an RTX 2060 SUPER they took
  a 30K prompt from 20.1 to 19.1 s (single runs, [#10236](https://github.com/Niko1221/Strata/issues/10236)).
- **llama.cpp on an RTX 2060:** our `build` compiles for GTX 10 and RTX 30 (`61-virtual;80-virtual`). That is right for a GTX 1660, where a build for its own generation read about five times slower
  ([#30524](https://github.com/ggml-org/llama.cpp/issues/30524)), but an RTX 2060 then probably runs without its tensor cores. Compare `bin/bun-engine build -DCMAKE_CUDA_ARCHITECTURES=75`.
- **Agents:** add to the chat, never rewrite it. Deleting old tool output saved 33 % of the prompt but six times more text had to be read again, and 26 instead of 29 of 100 tasks were solved
  ([2610.34763](https://arxiv.org/abs/2610.34763) ★). Shorten tool output before it enters the chat.

**Not worth building here:** loading the next layer's experts onto the card in advance (over PCIe 3.0 even perfect guesses took 1.65 times as long as computing them on the CPU,
[Myla](https://arxiv.org/abs/2612.13878) ★); a cleverer expert cache alone (3 % to 24 % of the experts on a GTX 1660 SUPER gave 18 %, and the window moved to RAM as well); faster kernels for the linear
attention (1.5 % of the time of a 32K prompt on a GTX 1650); replacing a missing expert by a similar one (GSM8K 0.70 → 0.07, [SpecMD](https://arxiv.org/abs/2602.03921)).

**Measure first** ([commands per card](<reports/RustingStrata schneller auf 1660 und 2060.md#testreihenfolge-für-jede-karte>)): the 28-32 tok/s come from a PC with a Ryzen 5 2600, a SATA SSD and 31 GB of RAM. Whether the CPU, PCIe or the SSD is the limit on the target PC (Ryzen 7 5800X, NVMe, 16 GB) is unknown,
and it decides which table counts. `--set STRATA_PF_PROF=1` prints where a prompt's time goes.

##### Several users at once and faster prompts: which papers fit

Searched and read on 28 December 2026 (★ = passages read, not only the abstract). **The six chosen ones are built** as [patches 19 to 24](patches/rustingstrata/README.md), each with a switch of its own and off
unless asked. **None has run on a card, and no speed is measured.** No paper measured a 6 GB card.

**Where RustingStrata stands today** ([source](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/main.rs), [its own figures](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/HOSTING.md)):

- With `--parallel N` up to 4 chats share a step. On an RTX 3060 with Qwen4 (Q5_K_M, 30 GB of RAM) 1 / 2 / 4 / 8 chats wrote 44 / 62 / 73 / 72 tok/s in total: **more than 4 at once gain nothing.**
- Prompts are read one after the other, and between two pieces the other chats write for as long as the piece took. Bigger pieces read faster but stop the others longer: 4,096 tokens paused them for 2.2 s, 512 for 0.4 s.
- There are no MTP drafts, and the checkpoints inside a long prompt exist for one chat only.

**What is built, and how to turn it on:** `bin/bun-engine rusting tune` tries all of it with 2, 4 and 8 chats and keeps what is faster. By hand:

```bash
bin/bun-engine rusting run --parallel 4 --set STRATA_QUEUE=1 --set STRATA_PF_WAVE=1 --set STRATA_CKPT=1     # check: "env     :" names them
```

| Patch | Switch | For | What differs from the paper |
|---|---|---|---|
| 19 AgentServe | `STRATA_QUEUE=1` | a short message is answered while a long prompt is being read | only the order; the card is not divided |
| 20 Layered Prefill | `STRATA_PF_WAVE=1` | faster prompts: experts are copied once for 8,192 tokens instead of once for 2,048 | the experts of a layer come over PCIe; needs about 0.6 GB more of the experts' video memory while a prompt is read |
| 21 FrontierReplay, HiState | `STRATA_CKPT=1`, `STRATA_CKPT_DIR=DIR` | another question about the same long text starts from what is already read; also for a second chat of the same key | the points lie every 4,096 tokens (with patch 20 every 8,192) |
| 22 BigRabbit | `STRATA_RIGHT_SIZE=1` | the best number of chats per step, found while running | the others take turns instead of being parked |
| 23 Ostinato | `STRATA_SHORT_CPU=1` | messages below 256 tokens: the CPU computes the missing experts, nothing is copied | one card; **answers can differ slightly** |
| 24 Bevy | `STRATA_RUN_AHEAD=1` | chats do not wait for each other's experts, layer by layer | a missing expert goes into the RAM and to the CPU, not to the card |

| | Paper | Idea | What its authors measured | Same answers? | For us |
|---|---|---|---|---|---|
| **1** | [Layered Prefill](https://arxiv.org/abs/2510.08055) ★ | read the prompt layer by layer, not piece by piece: each layer's experts are loaded once for the whole prompt, and other chats write between two layers | 39 % fewer expert loads on long prompts, first token after 1.24 instead of 3.00 s, on H100s that hold the whole model. With pieces of 2,048 tokens it was no faster there | yes | **both goals at once.** Here experts come over PCIe, so repeated loading costs far more than in the paper |
| **2** | [BigRabbit](https://arxiv.org/abs/2612.22935) ★, [code](https://github.com/ProjectDMX/BigRabbit) | finds the best number of chats per step while running, and parks the newest in RAM when there are too many | up to 1.75x Strata's total, 64 sessions, RTX 4090 and larger. For Qwen3.6-35B the best number fell from 16 to 4 as chats grew from 1K to 30K tokens | not stated | small first step: measure the best number per PC. All of it is 12,900 lines |
| **3** | [AgentServe](https://arxiv.org/abs/2603.10342) ★ | new long prompts wait in their own queue, short additions go first, within a budget that follows the writing speed | first token up to 2.8x sooner, writing up to 2.7x steadier; models that fit the card (RTX A5000, 5090) | not stated; only the order changes | the queue rules only, not the splitting of the card. Smallest change of all |
| **4** | [FrontierReplay](https://arxiv.org/abs/2611.26020) ★, [HiState](https://arxiv.org/abs/2610.41508) ★ | more points from which a chat can be continued, for models with recurrent layers like Qwen4; HiState keeps them on the SSD | FrontierReplay: median first token 16-46 % sooner on Qwen3.5-9B. HiState: the slowest 1 % up to 5.73x sooner (H100) | FrontierReplay: yes, except at near ties | checkpoints for every chat, and one shared system prompt for all users of a key |
| 5 | [Ostinato](https://arxiv.org/abs/2611.11533) ★ | additions below 512 tokens: experts on the card there, the others on the CPU, nothing copied | wait after a tool call 47-55 % shorter (four RTX 4090D) | its stated aim | close to `--prefill-cpu`; new would be the limit by length |
| 6 | [Bevy](https://arxiv.org/abs/2611.04794) ★ | chats whose experts are there run ahead while the others wait for theirs | up to 3.46x llama.cpp in total, on machines with shared memory | yes | only if the SSD is the limit (16 GB of RAM); a large change |

**Why number 1 first, an estimate:** a prompt of 22,500 tokens in pieces of 512 passes all layers 44 times. If about 12 GB of experts are not on the card, that is some 500 GB over PCIe 3.0, more than 40 of the 61.5 s
that gredo11dev measured with 1.9.0. Pieces of 2,048 tokens (our patch 16) need about 11 s for it, layer by layer about 1 s, or about 3 s in three rounds as patch 20 does. The price is a buffer for the tokens between two layers; ours lies on the card (32 KB per token), so 8,192 tokens at once.
The computing itself does not get faster, so measure first with `--set STRATA_PF_PROF=1` whether loading really is the brake.

**Checked without a card,** on a stand-in for the driver with a tiny model: with 19, 20, 21 and 24 every chat gets the same bits as without them (four chats at once, half of the experts not on the card, a slow SSD imitated, also with MTP drafts for 20).
With 23 the last digits differ, as intended. Memory at 256K on 6 GB: reading layer by layer borrows more room from the experts while a prompt is read (995 instead of 1,384 of them stay on the card). **It says nothing about speed.**
The engine's server, asked by five users at once, answered the same with and without the switches; the short message came before the long prompt instead of after it.

**Next:** measure on a card, first `--parallel 1, 2, 4` without the switches, then with them. `rusting tune` does both in one night.

**Not taken:** [PDScope](https://arxiv.org/abs/2610.39216) ★ needs a predictor trained per model and was compared at 24 GB; [TideKV](https://arxiv.org/abs/2610.24499) ★ reads layer by layer too but throws parts of the window away; [Suffix Replay](https://arxiv.org/abs/2609.33477) is simpler than
FrontierReplay but lost 13-17 % on a long-text test (measured by FrontierReplay's authors); [VAMP](https://arxiv.org/abs/2609.13537) ★ moves the border between experts and window on the card, and at 256K our window is in RAM.

Uses RustingStrata by Vasyl Trefilov.

### 7. Optional: NVIDIA GPU through Bantam (llama.cpp; can use the boards in the same chat)

Bantam runs everything but the routed experts on the GPU, the FPGA boards run the experts. Needs the CUDA toolkit, clang,
cmake, ninja, Python 3 and ~16 GB of free disk space. Never run on a real GPU or board so far: report errors verbatim.

```bash
git submodule update --init
scripts/gpu_driver.sh           # check: last line "result    ready"; otherwise ask the human before: scripts/gpu_driver.sh install
bin/bun-engine build             # check: the last line starts with "BUN_ENGINE:"
bin/bun-engine split-model       # MODEL=... if the GGUF is elsewhere
CARDS=0 bin/bun-engine run --dry-run      # check: a line "plan    : AitherZeal ..."
CARDS=0 bin/bun-engine run       # GPU + CPU experts; test it with the curl command of section 5
```
With boards (after section 6 up to the vfio setup; the images here are different ones, experts only):
```bash
CARDS=3 bin/bun-engine pack
CARDS=3 bin/bun-engine run       # check: "[bun-engine] experts on 3 FPGA board(s): 10240 of 10240 resident"
```
Unsloth's UD-IQ3_XXS instead of AitherZeal (no `split-model` / `pack` step):
```bash
bin/bun-engine download UD-IQ3_XXS
CARDS=3 bin/bun-engine layers UD-IQ3_XXS              # check: "... layers go to the boards"; report the type list
CARDS=3 bin/bun-engine run --quant UD-IQ3_XXS         # check: "[bun-engine] N expert layers go to 3 FPGA board(s)"
```
Newer Bantam: `bin/bun-engine update` (goes back by itself if the new version does not work). Details: `docs/bantam.md`.

#### Find the fastest settings (do this first on real hardware)
```bash
bin/bun-engine build                   # check: the GPUs are listed at the end
CARDS=0 bin/bun-engine tune            # CARDS = number of boards; one of two GPUs: CUDA_VISIBLE_DEVICES=0
runs/bantam/start-tuned.sh             # the fastest setup, OpenAI-compatible API on 127.0.0.1:8080
```
Every try loads the model again. Report the whole output and `runs/bantam/tune.json` to the human; the log of the last try is
`runs/bantam/tune.log`.

#### Several GPUs and boards together (cluster)
```bash
CARDS=0 bin/bun-engine cluster --mtp          # two GPUs, no board: shared expert cache + draft head; needs ~18 GiB RAM (not on 16 GB)
CARDS=1 bin/bun-engine cluster --dry-run      # check: every GPU is listed; "cache misses of N layers" (needs ~18 GiB RAM)
CARDS=1 bin/bun-engine cluster                # OpenAI-compatible API on 127.0.0.1:8080
# check in the log: "[bun-engine] experts: N MoE layer calls on the FPGAs" with N > 0
```

#### Several people at the same time (serve)
Ask the human before you open a port to the network: plain HTTP, no encryption.
```bash
bin/bun-engine build                                          # needed once after an update: contains the equal time split
bin/bun-engine users add NAME                                      # one key per person; hand it over privately
CARDS=0 bin/bun-engine serve --users 4 --mtp --dry-run             # check: "users   : 4 at a time" and no note about a missing time split
CARDS=0 Q4_HOST=<LAN address> bin/bun-engine serve --users 4 --mtp      # check: "ready   : http://..."
BENCH_KEYS=<key1>,<key2> bin/bun-engine bench http://<LAN address>:8080 --users 2      # check: similar tok/s for every user
```
Keys are in `runs/bantam/users.txt` (never commit it); adding and removing works while the server runs.

#### Muse Glimmer 1.5 30B
Dense model, other files and another planner than Qwen4. Default file: ternary hybrid, see [Muse, ternary](#muse-ternary). **With boards** you
need the Q4_K file instead. Ask before downloading (15.7 GB). Needs ~16 GB of free RAM with `CARDS=0`, more than the 16 GB target PC has free. On one RTX 3060 the ternary hybrid is the
main path ([Muse ternary on one RTX 3060](#muse-ternary-on-one-rtx-3060-12-gb-the-main-path-for-muse)); Q4_K is the
[second option](#second-option-on-one-rtx-3060-12-gb-muse-glimmer-q4_k).
```bash
bin/bun-engine build                     # check: no "error:", prints "Linking CXX shared module libggml-bun-engine.so" (or "no work to do")
bin/bun-engine download muse-q4k
export MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
CARDS=4 bin/bun-engine start muse --dry-run   # check: "FPGA    : 4 board(s): feed-forward weights of N layers" with N > 0
CARDS=4 bin/bun-engine start muse             # check in "bin/bun-engine logs muse": "[bun-engine] N feed-forward layers (6656 x 19968) go to 4 FPGA board(s)"
```
Details and limits: `docs/muse.md`.

#### Embeddings (for search in your own files)

A small model beside the chat model, [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) (Apache 2.0, many languages,
1024 numbers per text), served by llama-server on the CPU, so the card stays with the chat model. Ask before downloading (640 MB). Tried on a CPU
with a small stand-in model only, not yet with this one.

```bash
bin/bun-engine build                                    # if not done already
bin/bun-engine download embed                                # check: "checksum ok"
bin/bun-engine start embed                                   # check: "ready   : http://127.0.0.1:8081/v1/embeddings"
curl -s http://127.0.0.1:8081/v1/embeddings -H 'Content-Type: application/json' -d '{"input":["hello"]}'   # check: "embedding" with numbers
```

It takes about 1.5 GB of memory of its own ([measured](#3-this-fork-cpu-only) with random weights of the same size); `-- -fa on -ctk q8_0 -ctv q8_0` saves 0.4 GB more
and changes the numbers a little (then embed all files again). `--gpu N` puts it on card N instead, which then has that much less for the chat model; `--port` moves it. A text may have up to 8192 tokens. Queries work a
little better with a one-line instruction in front, as the model page shows.

##### Better work from the model: what embeddings bring, and what JEPA does not

Read on 29 December 2026, nothing of it measured here. In short: embeddings help by giving the model **the right text**; JEPA as a training method has not reliably improved a finished text model.

| Idea | What was found | Here |
|---|---|---|
| **Search by meaning** beside `grep`; the model reads only the hits | [Cursor](https://cursor.com/blog/semsearch), the maker's own figures: 12.5 % more accurate answers about code on average (6.5 to 23.5 % by model), but only 0.3 % more code kept in daily use, 2.6 % with 1,000 files or more. Both searches together did best | the server `embed` exists; **an index and a tool for the coding agent do not**. It could pay twice, because reading prompts is [what takes the time](#bottlenecks) |
| **Memory:** solved tasks and decisions as vectors, the similar ones go into the next prompt | the same technique; no figures looked up | not built |
| **Several answers, the best one picked** from the model's inner states | [CLUE](https://arxiv.org/abs/2510.01591) needs no training, only earlier right and wrong solutions, and beats a model as judge. [Another study](https://arxiv.org/abs/2607.18553): a picker that sees only the surface of the answers does about as well | not built. Several answers take several times as long on a 6 GB card; for code, tests are the better judge |
| **Noticing an agent that repeats itself,** by how alike its last steps are | an idea, no source | the engine already notices repeated text and the same call with the same result, [without embeddings](#replies-that-go-in-circles). Embeddings would add steps that only mean the same; `pool talk` does that [between two models](#two-qwen4-talk-with-each-other), never run with the real ones |
| **JEPA losses while fine-tuning** | [LLM-JEPA](https://arxiv.org/abs/2509.14252) reports clear gains. [A later audit](https://arxiv.org/abs/2605.15394) of 22 added training goals, JEPA among them, found none that holds up statistically (Llama 3.2 1B) | nothing to gain for a finished Qwen4 on these PCs. More: [research notes](<research_notes/JEPA Nutzen für bun engine/02_llm_inference.md>) |

For a small repository `grep` is often enough. `embed` takes about 1.5 GB of RAM, which is much on a PC with 16 GB.

#### Chats without an end

Two ways, alone or together. **Neither has run with the real model:** the diet was tried with stand-ins for both models, the endless window with a tiny Qwen4 on a simulated card, on one PC and as a cluster. How good the answers are afterwards, and how fast, nobody has measured.

| | [Context diet](#context-diet) (`start diet`) | Endless window (`start rusting --endless`) |
|---|---|---|
| What it does | finds old passages with the embedding model and sends only those | the engine drops from its memory what the model no longer looks at |
| The model sees | the exact words of a few old passages, the latest messages | everything it read, but old details only as far as they were used lately |
| Works with | every engine, the pool, the [cluster](#qwen4-as-one-model-on-two-pcs) | Qwen4 on RustingStrata, also in the [cluster](#qwen4-as-one-model-on-two-pcs) |
| Costs | about 1.5 GB of RAM for the embedding model | nothing while the chat fits the window |

##### Context diet

```bash
bin/bun-engine download embed                                        # once, 640 MB, on the PC that searches
bin/bun-engine start diet --url http://127.0.0.1:8080/v1             # in front of the model on port 8080
bin/bun-engine start diet --on me@laptop --url http://127.0.0.1:8080/v1   # the same, but embedding model and database are on the laptop
```

Your program then talks to `http://127.0.0.1:8088/v1`. A chat of up to `--budget` tokens (16,384) goes through unchanged. Of a longer one the model gets, in this order:

1. the system prompt and the tools, always whole;
2. **passages of the older chat that fit the question. They always get `--share` per cent of the budget (25)**, filled with the best ones there are;
3. the latest messages word for word. A tool call and its result stay together.

- **It keeps what the engine has read.** What was sent once stays the same, and new messages only follow behind it. When the budget is full, everything is put together anew and read once, about 10,000 tokens.
- **You should not notice that:** from three quarters of the budget on, the next version is put together after an answer and given to the model to read, while you read the answer. Your next message finds it read. If you are faster, the old version answers at once: a model
  that takes one chat at a time stops reading ahead, one that takes several (`cluster --users 2`, `--parallel`) reads on beside your answer. With `cluster --users 1` use `--no-ahead`: two PCs cannot stop in the middle of a prompt. If all places of the model are in use, reading ahead can push another chat out.
- **A question waits one second at most** for its vector. After that, passages are found by their words.
- **What it gains:** a chat of 160,000 tokens fits a window of 32,000, and after a restart, or when the chat was dropped, 16,000 tokens are read instead of 160,000. While the engine still has the chat, it reads only the new message anyway, and the diet gains nothing there.
- **What it costs:** the model does not see the rest. A text in front of the passages says how many messages are missing, so that it asks instead of guessing. A list or a file that is spread over many passages may come back with holes.
- **The database** (`runs/diet/memory.sqlite`, or `--db FILE`) holds vectors and checksums, no text. New passages get their vector while the model answers; one without a vector yet is found by its words. The oldest unused ones go beyond 200,000 vectors, about 400 MB.
- **`--on PC`** needs an SSH key (`ssh me@laptop true` asks for nothing) and this repository there, in `~/bun-engine` or `--on me@laptop:DIR`. The chat goes through SSH, encrypted.
- `/v1/messages` and `/v1/responses` go through unchanged; only `/v1/chat/completions` is shortened.

##### Endless window

```bash
bin/bun-engine rusting build                              # once: patch 47 is new; in the cluster the other PC gets the build by itself
bin/bun-engine start rusting --endless                    # one PC
bin/bun-engine cluster --rusting me@laptop --endless      # the cluster, typed on the server
```

[Patch 47](RUSTING_PATCHES.md). Three quarters of Qwen4's layers keep a state of fixed size, which has no end. The others keep something of every token, and that fills the window, but each token only looks at a few blocks of it. When the window is three quarters full, each of these
layers keeps the blocks that were looked at most, lately above all, the system prompt and the latest eighth, and frees the rest, down to half a window.

**It runs beside the chat.** Nothing is summarized, and nothing is read again:

| Step | When | What it costs |
|---|---|---|
| count which blocks were looked at | with every token | one small kernel a layer |
| move kept blocks into places that got free | 512 blocks of one layer behind each token, also while the card waits (for the other PC, or for you) | calculated: about 1 MB a token over PCIe, under 1 ms, for some 300 tokens; a full 256K window |
| switch to the shorter window | once, between two tokens | what was written meanwhile, and one number |

A chat waits only if its window is full before that ends, which takes a quarter of the window in one go without a pause. The times are calculated from the sizes, **nothing is measured.**

- **Not the same as a larger window.** What nothing looked at lately is gone. Together with `start diet --budget N` close to the window, such passages come back as text.
- **Checked on the simulated card:** which blocks stay and that they stay whole, a prompt of two windows, a chat put aside and taken back, and the cluster gives the same bits as two cards in one PC. Its server kept a chat of 1,059 tokens going in a window of 768.
- **Unknown:** whether Qwen4 still answers well at positions beyond the length it was trained for.
- **In the cluster** the laptop decides when a chat is shortened; five numbers go over the network, and nobody waits for an answer. Each PC then moves its own blocks while it waits for the other one, which it does for a part of every token anyway. With `--users 2` a shortened chat still shares its steps with the other one, so both PCs stay busy.
- Not with a separate draft model. A chat with pictures is not squeezed, and a squeezed chat does not go to the [SSD](#chats-on-the-ssd).

##### Has somebody built this already?

Yes, both halves, and the tricks come from there. No code was taken.

| Work | What it does | Here |
|---|---|---|
| [Practical Online KV Cache Compaction for LLM Agents](https://arxiv.org/abs/2608.00902) | keeps the most attended original pairs in a running agent chat; on a hybrid Qwen3.5-27B 52.0 % solved instead of 52.5 % without, with a fifth of the pairs | the rule of `--endless`. Theirs waits for later queries to choose, ours too; a tenth instead of a fifth hurt there, so ours keeps half a window |
| [Fast KV Compaction via Attention Matching](https://arxiv.org/abs/2602.16284) | fits new values to the kept keys, without training | not used: fitting was not always better in the paper above |
| [REFRAG](https://arxiv.org/abs/2509.01092) | gives a model chunks as vectors and expands the relevant ones to text | the diet expands only; the vectors stay in the database |
| [Cartridges](https://arxiv.org/abs/2506.06266), gist tokens, ICAE, [xRAG](https://arxiv.org/abs/2405.13792) | press a text into a few hundred **learned** vectors | **not built.** It takes training through the whole model, which 6 GB cards cannot do and the engine has no backward pass for. The vectors of an embedding model do not help: the chat model cannot read them without a trained translator. And a fixed prompt is read only once anyway, then it is [kept](#chats-on-the-ssd) |

#### Speech (text to speech)

[NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) speaks text in nine languages (German and English among them) with 22 built-in
voices. It runs on the processor (AVX2), so the card stays with the chat model. Tried with stand-ins only, **not yet with the model**: nothing about
its speed or sound on this PC is measured.

**Before the download, the human does this:** accept the model's terms at the link above with their own Hugging Face account, read its licence
(NeuTTS Open License 1.1) and make a token with read access. Ask before downloading (the package about 125 MB, the model about 80 MB).
The package counts usage anonymously; our server turns that off (`NEUTTS_TELEMETRY=0`).

```bash
bin/bun-engine speak setup                           # its own Python environment in runs/speak, with neutts 2.0.1
runs/speak/venv/bin/hf auth login                    # once, the human: paste the token
bin/bun-engine download neutts                       # check: "downloaded into .../models/speak/neutts-mini-1"
bin/bun-engine start speak --language de             # check: "ready   : http://127.0.0.1:8082/v1/audio/speech"
curl -s http://127.0.0.1:8082/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Guten Morgen.","voice":"jonas","response_format":"wav"}' -o speech.wav   # check: speech.wav plays
bin/bun-engine speak measure                         # first audio, speed and memory: runs/measure/speak.md
```

On NixOS run these inside `nix-shell`: the package's libraries need what the shell puts into `LD_LIBRARY_PATH`.

| Request field | Meaning |
|---|---|
| `input` | the text, up to 4096 characters; long text is spoken sentence by sentence |
| `voice` | a voice from `GET /v1/audio/voices` (German: `jonas`, `lena`, `felix`); none or `alloy`: `--voice`, else the first voice of the language |
| `language` | the text's language (`de`, `en`, ...); without it the voice's, without a voice `--language` (`en`) |
| `response_format` | `mp3` (default), `wav`, `flac`, `opus`, or `pcm` (16 bit, 24 kHz, one channel), which is sent while it is made |

- **This PC only.** It listens on 127.0.0.1, also with `Q4_HOST`, and has no key: every program on this PC can use it.
- **Nothing is sent or fetched.** The library's usage report is off, and the server never downloads: all files come from the `download` commands.
- **Cloned voices:** clone a voice only with the speaker's permission. Run `download neutts-clone` (about 50 MB), then put a recording of 5 to 8
  seconds and its exact words into `models/speak/voices/` as `NAME.de.wav` and `NAME.de.txt` (without `.de`: the server's language). `NAME` is the
  voice after the next start. Recordings stay out of git.
- **Japanese** needs `download neutts-japanese` (107 MB).
- **Beside the chat model:** run `bin/bun-engine bench` once alone and once during `speak measure --repeat 20` to see what speaking costs it.

#### bun-engine: start, stop, status and a web page
[`bin/bun-engine`](bin/bun-engine) is the one command line of the repo. `start` runs a server of the sections above in the background; build and
download first, as described there. It took over from `scripts/bantam.sh`, which is gone: the commands have the same names (only `model` is now
`split-model`), and `bun-engine help NAME` explains one. Tried with stand-ins only (`python3 tests/bantam/cli_check.py`), and the background
servers also with llama-server and a tiny model on the CPU; not with a card or a real model file.
On NixOS run it inside `nix-shell`.

```bash
export PATH="$PWD/bin:$PATH"          # once per shell, in the repo
bun-engine start muse --ctx 16384     # check: "ready   : http://127.0.0.1:8080/v1"
bun-engine status                     # check: "muse   ready"
bun-engine logs muse -f               # the server's output; Ctrl-C ends only the watching
bun-engine stop                       # check: "muse   stopped"
```

| Command | What it does |
|---|---|
| `start muse\|qwen\|rusting\|bantam\|cluster\|ternary\|fpga\|embed\|speak [options]` | starts and returns when the server answers; options as for `rusting run --muse`, `rusting run` (both names), `run`, `cluster`, `ternary run`, `fpga`, `embed`, `speak`. `qwen` and `muse`: `--llama` takes llama.cpp, `--engine NAME` [another one](#which-engine-start-takes). `--port N`; `--no-wait` returns at once; `--dry-run` only prints the plan. `qwen` uses `runs/rusting/start-tuned.sh` of `rusting tune` if it is there |
| `start pool [--llama]` | all loaded models behind one address, port 8000 ([below](#hardware-pools-several-models)). `--llama`: this time Qwen4 on llama.cpp |
| `stop [NAME]` | ends the server and everything it started; without a name all of them, the web page too |
| `status [--json]` | state (`loading`, `ready`, `stopped`), address, process, running time, video memory |
| `logs [NAME] [-f] [-n N]` | the server's output, also after it ended |
| `web [--port N]` | the web page, port 8090 |
| `help [NAME]`, `help --json` | all commands, or more about one; `--json` is what the web page is built from |
| `strata`, `muse`, `run`, `cluster`, `download`, `build...`, `bench`, `measure`, ... | run in this terminal; `help` lists them all |

`muse` and `qwen` both use port 8080: run one of them, or give the second `--port`. State, logs and the web page's key are in `runs/cli/`.
Nothing starts by itself after a reboot.

**Web page.** `bun-engine web` prints a link like `http://127.0.0.1:8090/#...`. The page shows the servers, the pool and the logs, and its buttons run
the commands above. The part after `#` is the key: whoever has the link can start and stop servers and set their options, so do not pass it on.
The page listens on this PC only; from another one, run `ssh -L 8090:127.0.0.1:8090 USER@THIS-PC` there and open the same link. Servers started from
the page get the environment (`CARDS`, `Q4_HOST`, ...) of the shell that ran `bun-engine web`.

**Updates.** The page has no list of commands of its own: its servers, buttons and forms come from the table in `bin/bun-engine`. After an update
(`git pull`) the running web server takes over the new table, restarts itself in place if `scripts/web.py` changed, and an open page loads itself
again; the link stays the same. A web server started before 26 December 2026 cannot do that yet: `bun-engine stop web`, then `bun-engine web`, once.
A running pool server keeps its old code until it is stopped and started.

#### Hardware pools: several models
`bin/bun-engine start pool` (it runs [`scripts/pools.py`](scripts/pools.py)) starts one model server per pool and one address in front of them
(default port 8000). The `model` field of a request is the pool's name. First build and download what each engine needs, as in its own section.

```bash
bin/bun-engine pool example > runs/pools.json       # then edit
bin/bun-engine pool plan                            # check: every pool with its GPU, boards and cores, no "pools:" error
bin/bun-engine start pool                           # check: "ready   : NAME" for every model
```

<a id="pool-engines"></a>**Which engine:** Qwen4 and Muse run on RustingStrata if you name no other one. llama.cpp is a switch, Strata an engine you name. Nothing of this changes a file you already have.

| | RustingStrata (standard) | llama.cpp | Strata |
|---|---|---|---|
| first | `rusting build` | `build` | `strata setup` |
| one model | `pool add qwen` | `pool add qwen --llama` | `pool add qwen --engine strata` |
| the whole file, with Muse | `pool mode bundled` or `per-card` | the same with `--llama` | edit `"engine"` in `runs/pools.json` |
| only this time | | `start pool --llama` | |
| settings | those of `rusting tune`, by themselves | `--mtp --ctx 262144`, as `start qwen --llama` | plain `strata run`: put those of `strata tune` into `args` and `env` |
| can share a card (`--vram`) | no | yes | no |

- `start pool --llama` leaves out options that only the other engine knows, and says which. The window (`--ctx`) and the quant stay.
- **Muse** runs on RustingStrata too, with [limits](#rusting-muse). `pool add muse --llama`, or an option that only llama.cpp's Muse has (`--vram`, `--boards`, `-- --fast`), puts it on llama.cpp.
- **Speed:** [the table](#pool-speed).
- Tried with stand-in servers, not on a card.

##### Several Qwen4 models
There are two ways. Both work with `bin/bun-engine` and with its web page.

**Copies (fits one card).** One model is loaded and answers under several names; no second model is loaded, and the names share its speed. On RustingStrata they take
turns, which keeps its drafts, and nothing restarts. With `strata`, `cluster` and `muse` each copy counts as one more parallel user: adding or removing one restarts that server,
and with `cluster` and `muse` they also share the window equally.

```bash
bin/bun-engine pool add qwen
bin/bun-engine pool add qwen-agent --like qwen
bin/bun-engine pool add qwen-chat --like qwen
bin/bun-engine start pool
```

**Separate models (one card each, or `--llama` with `--vram`).** Each is its own process with its own files, chosen with `--quant`
or `--label` (Strata only, after `strata setup --label NAME`). Two `strata` models of the same file share its experts in
Linux's cache; `cluster` and `strata` with `--ram all` keep about 14 GB each, far more than 16 GB. Not tried on real cards.

```bash
bin/bun-engine pool add qwen --gpus 0
bin/bun-engine pool add qwen-own --gpus 1 --label mine
bin/bun-engine pool use qwen qwen-own     # run exactly these, unload all others
```

| Setting | Meaning |
|---|---|
| `engine` | `rusting` (Muse: with `--muse` in `args`), `strata`, `cluster` (Qwen4 on llama.cpp), `muse` (Muse on llama.cpp), `ternary`, `fpga` (boards, or the CPU), `embed` or `speak` |
| `gpus` | card numbers of `nvidia-smi`, or the name of an entry in `gpu_pools` |
| `vram` | MiB per card (`cluster`, `muse`). Two pools may share a card only if both set it and the sum fits the card |
| `boards`, `cores` | how many FPGA boards and physical CPU cores |
| `args`, `model`, `env` | further options of the engine; the GGUF (`muse`) or repo (`ternary`); environment |
| `off` | `true`: in the file, but not loaded; it takes no card, board or core |
| `remote` | address of another PC that runs the same model while its card is free (written by `pool remote`) |
| `like` | name of another model: this one is a copy that shares its server (see above) |

- A shared card computes the two models in turns. Leave a few hundred MiB free for CUDA itself.
- Every model is its own process, so a crash stops only that pool.
- Not tested: real GPUs, boards and models. Check: `python3 tests/bantam/pools_check.py` and `cli_check.py` (stand-in servers).

##### Add, load, unload and swap models while the pool runs
With [`bin/bun-engine`](#bun-engine-start-stop-status-and-a-web-page), which edits `runs/pools.json`, checks it and tells the running pool server.
On one RTX 3060 one of the two big models fits at a time:

```bash
bin/bun-engine pool group main --gpus 0                     # optional: a name for a group of cards
bin/bun-engine pool add muse --pool main -- --ctx 16384    # check: "added   : model muse"
bin/bun-engine pool add qwen --pool main --off             # in the file, not loaded
bin/bun-engine start pool                                   # check: "ready   : muse"
bin/bun-engine pool switch qwen                            # check: "unloaded: muse" and "ready   : qwen"
bin/bun-engine pool                                         # card pools, models and what is loaded
```

| Command | What it does |
|---|---|
| `pool add NAME [--engine E \| --llama] [--pool P \| --gpus 0,1] [--vram MiB] [--cores N] [--boards N] [--model FILE] [--off] [-- options]` | adds a model and loads it. `--engine` can be left out for the names `muse` and `qwen`, the card on a PC with one card |
| `pool load NAME...` / `unload NAME...` / `remove NAME` | the other models keep running |
| `pool switch NAME` | loads NAME and unloads the models on its cards |
| `pool group NAME --gpus 0 [--vram MiB]` / `pool ungroup NAME` | the named groups of cards (`gpu_pools`) |
| `pool remote NAME URL [--key KEY]` / `pool remote NAME off` | another PC answers first while its card is free ([how](#the-gaming-pc-helps-while-nobody-plays)) |
| `pool talk TOPIC` | two models of the pool talk with each other, JEPA listens in between ([how](#two-qwen4-talk-with-each-other)) |
| `pool swap OLD NEW` | unloads OLD, then loads NEW; a `muse` or `qwen...` not in the file yet takes OLD's cards |
| `pool reload` | takes over a `runs/pools.json` edited by hand |
| `pool mode per-card\|bundled [--engine rusting] [--llama]` | writes the pool for this PC: one card per model, or all cards for one model; with `--engine rusting` [only Qwen4, on every card](#rusting-two-cards); with `--llama` Qwen4 on llama.cpp ([below](#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060)) |

- Cores are split equally unless a model has `--cores`. Loading a model can then take cores from a running one, which is restarted (the command
  says so). Unloading restarts nothing: a model keeps its cores until it is restarted (`pool unload`, then `pool load`).
- A request for a model that is not loaded gets HTTP 503; it is not loaded by itself. Requests to a model that is being unloaded are cut off.
- A model on RustingStrata without options of its own starts with what `rusting tune` found; one on Strata does not use `strata tune` by itself ([table](#pool-engines)).

##### Muse ternary on one RTX 3060 12 GB (the main path for Muse)

The ternary files fit the 3060 whole, with no layer in system RAM, if enough of its memory is free: about 11,150 MiB for the hybrid and
8,500 MiB for the pure file (planned at 16K, not measured on a card). A desktop on the same card can leave too little for the hybrid: run the
PC without one, or take the pure file.

- **Hybrid** (default, 11.7 GB): estimated 22-23 tok/s on the 3060 alone, 16K, no draft. **Nothing measured.**
- **Pure ternary** (8.8 GB): estimated ~34 tok/s, same conditions. **Nothing measured.**

1. Find the 3060's number: `nvidia-smi -L` (call it `N` below), and its free memory: `nvidia-smi --query-gpu=memory.free --format=csv`.
2. Build, download and run:
```bash
bin/bun-engine build                                     # needs the CUDA toolkit; check: no error at the end
unset MUSE_MODEL                                              # if it is still set, muse would run that file
bin/bun-engine download muse                                  # hybrid, 11.7 GB; ask the human first. check: "checksum ok"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --llama --ctx 16384 --dry-run   # check: "CPU     : feed-forward weights of 0 layers"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --llama --ctx 16384
```

For the pure file, run `bin/bun-engine download muse-ternary` and set `MUSE_MODEL` to `models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf`
before the last command. The ternary kernels in CUDA have not been measured on these cards.

**Measure it** (nothing of this has been measured on a card yet). Stop the server first (`bin/bun-engine stop muse`); every setting loads the model again:

```bash
CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine measure muse --list      # the settings, and which download a missing one needs
CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine measure muse             # report: runs/measure/muse.md, send this back
```

It runs the hybrid at 16K, 64K, 128K, 256K and 256K with the KV cache in RAM (`--kv-host`), from 64K on also behind a long prompt, and keeps three
sample answers. With the files of `download muse-fast` and `download muse-iq3` it measures those too. A setting that does not start is noted in the
report and the next one still runs. `--lookup /your/project` adds drafts from your files, `--only 256K` runs a part.

The ternary files answer worse than Q4_K: perplexity 9.25 for the hybrid and 16.93 for the pure file, against 6.3 for Q4_K (the authors'
WikiText-2 numbers, [docs/muse.md](docs/muse.md#the-model-files)).

The server runs in the background: `bin/bun-engine status`, `logs muse`, `stop muse` ([commands](#bun-engine-start-stop-status-and-a-web-page)).

##### Second option on one RTX 3060 12 GB: Muse Glimmer Q4_K

The Q4_K file is 15.7 GB and the card has 12 GB of video memory, so some layers stay in system RAM and every token is slower.
The estimate is 4-7 tok/s at 16K, and it is probably too high ([docs/muse.md](docs/muse.md#with-an-rtx-3060-12-gb)). **Nothing measured.**
Needs about 24 GB RAM (more than the 16 GB target PC has) and the CUDA toolkit. Ask the human before the download (15.7 GB).

1. Find the 3060's number: `nvidia-smi -L` (call it `N` below).
2. Build and download:
```bash
bin/bun-engine build                         # check: no error at the end
bin/bun-engine download muse-q4k                  # check: "checksum ok"
export MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```
3. Check the memory plan before the first run. `--dry-run` shows what goes on the card and the video memory per part (the `VRAM    :`
   line). `--plan-compare` lists, per KV cache type and buffer size, how many layers stay off the card:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --llama --ctx 16384 --dry-run
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --llama --ctx 16384 --plan-compare
```
4. Run:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N CARDS=0 bin/bun-engine start muse --llama --ctx 16384
```

- `muse` picks the KV cache type and buffers to fit. `--kv q4_0` is the default; 256K is possible only if the plan says it fits.
- **Slower than the 3-bit file on the same card.** The 3-bit file fits the card whole and is the faster choice by estimate
  ([3-bit on one 3060](#rtx-3060-12-gb-qwen4-and-muse)). Use Q4_K when quality matters more than speed.
- Boards do not help a single 3060 setup on this path unless you add them as described under [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b).
- `unset MUSE_MODEL` before going back to the ternary files.

##### Muse on Strata, to compare (3-bit or Q4_K)

Nothing to build: Strata's setup downloads a ready-made engine (about 600 MB with CUDA 13, 900 MB with CUDA 12) and Python packages. **Nothing has run on a card**, and the ternary
files do not work here. Ask the human before the downloads. `N` is the 3060's number (`nvidia-smi -L`).

```bash
bin/bun-engine download muse-fast                          # check: "checksum ok" twice
bin/bun-engine strata setup --muse --main N                # check: the last line starts with "ready"
bin/bun-engine start muse --strata --main N                # check: "ready   : http://127.0.0.1:8080/v1"
```

Memory, options and limits: [docs/muse.md](docs/muse.md#muse-on-strata). Compare the two with `bin/bun-engine measure muse`
(row "3-bit in Strata").

##### RTX 3060 12 GB: Qwen4 and Muse
The 3060 is **added** to the RTX 2060 and the GTX 1660: Qwen4 runs on the 2060, Muse on the 3060 and the 1660. No board needed. Not tested on real cards.
Needs Rust 1.95, the CUDA toolkit and three PCIe slots. Ask the human before the downloads (about 28 GB and 11.7 GB).

1. Find the card numbers. [`configs/pools-rtx3060.json`](configs/pools-rtx3060.json) assumes `0` = 2060, `1` = 1660, `2` = 3060. If your list differs,
   change `gpus` in the file.
```bash
nvidia-smi -L                                     # check: three cards, one of them "RTX 3060"
```
2. Prepare both models:
```bash
bin/bun-engine download UD-IQ3_XXS
bin/bun-engine rusting build                 # NixOS: in "nix-shell shell-rusting.nix". Check: "built   :"
bin/bun-engine download muse
```
3. Check, then start. The file gives each model 3 physical CPU cores (a CPU with 6 or more); lower `cores` on a smaller one.
```bash
bin/bun-engine pool plan configs/pools-rtx3060.json       # check: "qwen ... GPU 0" and "muse ... GPU 2,1", no "pools:" error
mkdir -p runs && cp -i configs/pools-rtx3060.json runs/pools.json   # ask the human before replacing an existing one
bin/bun-engine start pool                                 # check: "ready   : qwen" and "ready   : muse"
```

- **With less than 24 GB RAM, or with the 3060 as the only card, run one model alone,** as below.
- **Muse alone:** `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 CARDS=0 bin/bun-engine start muse --llama --ctx 16384` (`2,1` adds the 1660).
- **Qwen4 alone:** `bin/bun-engine strata setup` picks the fastest card (the 3060) if `--main` is left out. Estimated 54-77 tok/s, 67-96 for code. An owner with 16 GB of RAM measured 121-125 in short chats with a smaller file ([table](#what-others-measured)).
- **3060 instead of the 2060, or as the only card:** skip the pools. Use the two "alone" lines with the number from `nvidia-smi -L`.
- Muse speed on llama.cpp (`--llama`), estimated: about 22-23 tok/s on the 3060 alone, 25 with a second card ([table](docs/muse.md#with-an-rtx-3060-12-gb)).
- **Most tok/s for Muse on the 3060 alone:** a 3-bit file with a small draft model ([details](docs/muse.md#--fast-drafting-with-a-small-model)). Ask the human
  before the download (13.5 GB). On NixOS run the commands inside `nix-shell`. With more cards than the 3060, put
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N` in front of the command (N: its number in `nvidia-smi -L`).
```bash
bin/bun-engine build                                          # check: no error at the end
bin/bun-engine download muse-fast                                  # check: "checksum ok" twice
CARDS=0 bin/bun-engine start muse --fast --ctx 16384 --dry-run     # check: "CPU     : feed-forward weights of 0 layers", "draft   :"
CARDS=0 bin/bun-engine start muse --fast --ctx 16384
```

##### Strata forks: faster kernels and a second Muse engine (RTX 3060)
Taken from forks of [Strata](https://github.com/Niko1221/Strata). Both parts are built here, **neither has run on a card of this project**, and what
they gain on an RTX 3060 is unknown: measure. The RTX 2060 and the GTX 1660 get nothing from them. All of it is optional.

**Qwen4:** three kernels ([Strata patches 01-03](patches/strata/README.md)) in our own build of Strata, after `strata setup`. In `nix-shell` on NixOS.
```bash
bin/bun-engine strata build             # check: the line starting with "built   :" (compiles for a long time)
bin/bun-engine strata tune --own        # check: lines starting with "fork:", then "best    :"
bin/bun-engine strata check             # check: "same answers"
```
`strata tune` without `--own` measures the installed engine; keep the start file of the faster of the two (`tune` overwrites it). `bin/bun-engine start qwen`
uses that file.

**Muse:** the engine of [alesha-pro/strata](https://github.com/alesha-pro/strata) for RTX 30 cards, on one card. It needs CUDA 13, which NixOS 25.05 does
not have: [`shell-glimmer.nix`](shell-glimmer.nix) takes it from nixos-26.05 and changes nothing on the system. Ask the human before the download (12.6 GB).
```bash
nix-shell shell-glimmer.nix                         # once, to build (NixOS; elsewhere: CUDA 13, cmake, OpenSSL, Python with jinja2 and tokenizers)
bin/bun-engine build-glimmer15                      # check: the line starting with "built   :"
bin/bun-engine download muse-glimmer15              # check: "checksum ok" twice
exit
bin/bun-engine start muse --glimmer15 --dry-run     # check: "on card" names the number of the RTX 3060
bin/bun-engine start muse --glimmer15               # check: "ready   : http://127.0.0.1:8080/v1"
```
- **Window:** 256K (`--ctx N` for less). Read off its code, it then takes up to about 8 GB of RAM. Its author's run on an **RTX 3090** read 260,656
  tokens in 11,760 MiB of video memory; whether that fits a 3060 that also drives a screen is not tested (`--ctx` smaller helps).
- One request at a time, no draft model, no images, no FPGA boards, and no key: leave the address at 127.0.0.1.

**One card per model, or all cards for one.** `pool mode` reads the cards of this PC and writes `runs/pools.json` (the old one stays as `.bak`).

| Command | What it sets up |
|---|---|
| `bin/bun-engine pool mode per-card` | two models at once: Muse on the 3060, Qwen4 on the next card. The engine above for Muse: `pool remove muse`, then `pool add muse --gpus N -- --glimmer15 --ctx 65536` |
| `bin/bun-engine pool mode bundled` | every card for one model; `bin/bun-engine pool switch muse` or `qwen` changes over |

```bash
bin/bun-engine pool mode bundled        # check: "mode    : bundled"
bin/bun-engine start pool               # check: "ready   : qwen"
```
**On 16 GB of RAM use `bundled`.** `per-card` loads two models and wants 24 GB or more: expect swapping or a failed start.

##### Two models on two cards: Qwen4 on the RTX 2060, Muse on the GTX 1660
No board needed. Not tested on real cards. Needs Rust 1.95 and the CUDA toolkit. Ask the human before the downloads (about 28 GB and 11.7 GB).

1. Find the card numbers. In the steps below the 2060 is `0` and the 1660 is `1`; swap them if your list differs.
```bash
nvidia-smi -L                                     # check: one line per card, with number and name
```
2. Prepare Qwen4 (RustingStrata, on the 2060):
```bash
bin/bun-engine download UD-IQ3_XXS
bin/bun-engine rusting build                      # NixOS: in "nix-shell shell-rusting.nix". Check: "built   :"
```
3. Prepare Muse (RustingStrata, on the 1660; its [limits](#rusting-muse)):
```bash
bin/bun-engine download muse
bin/bun-engine start muse --main 1 --ctx 8192 --dry-run      # check: "card    :" names the GTX 1660, no error
```
4. Write `runs/pools.json` (`cores`: physical CPU cores per model; these are for a CPU with 6, adjust to yours):
```bash
mkdir -p runs
cat > runs/pools.json <<'JSON'
{"port": 8000,
 "gpu_pools": {"big": {"gpus": [0]}, "small": {"gpus": [1]}},
 "pools": {
  "qwen": {"engine": "rusting", "gpus": "big", "cores": 4},
  "muse": {"engine": "rusting", "gpus": "small", "cores": 2, "args": ["--muse", "--ctx", "8192"]}}}
JSON
```
5. Check, then start:
```bash
bin/bun-engine pool plan        # check: "qwen ... GPU 0" and "muse ... GPU 1", no "pools:" error
bin/bun-engine start pool       # check: "ready   : qwen" and "ready   : muse"
```
6. One request per model:
```bash
for m in qwen muse; do
  curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"'$m'","messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32}'; echo
done                            # check: a sensible answer from each
```

- Muse (11.7 GB) does not fit the 1660's 6 GB: most of it runs on the CPU from RAM, so expect it to be much slower than on the card alone.
- **With less than 24 GB RAM do not run both at once:** start one pool only (delete the other one from `runs/pools.json`).
- Both models need their RAM at the same time and share the CPU's memory bandwidth. Check `free -h` while both run; heavy swapping means too little RAM.
- `bin/bun-engine stop pool` stops both.

#### Two servers: GPUs and boards side by side (dual)
For two requests at a time; one chat does not get faster. Untested on hardware. Needs section 3 (`bun-engine-server`), section 4 (AitherZeal),
section 6 (boards bound, `board pack` done) and for the GPUs either Strata (section 7a, recommended) or `bin/bun-engine build`. The expert-only
images of `bin/bun-engine pack` do not work here.
```bash
CARDS=1 bin/bun-engine dual --strata --dry-run      # check: two "command" lines, no CPU number in both "taskset" lists, no "note"
CARDS=1 bin/bun-engine dual --strata                # check: "ready" for the GPUs and for the boards; Ctrl-C stops both
bin/bun-engine bench http://127.0.0.1:8080 --with http://127.0.0.1:8081      # in a second terminal
CARDS=1 bin/bun-engine dual --ctx 65536             # the same with llama.cpp on the GPUs
```
Window of the board server: 65536 tokens; `CTX=131072` in front of the command costs about 2 % of its speed (measured by the original project).

If the GPU server loses much speed in the "together" column, give the boards fewer CPU cores: `--board-cores N` (default: half), the same number for
`board pack` and `board tune`, because the shares depend on it.

##### A laptop with a GPU as second machine (e.g. Lenovo Legion 5, RTX 2060 6 GB)
Untested on hardware. Wired Ethernet, not Wi-Fi; charger plugged in, performance mode (Fn+Q). Both machines: same repo commit and the
same engine. The laptop does not need the model file.
```bash
# laptop (no board in use):
bin/bun-engine build
bin/bun-engine worker <laptop LAN address>
# main PC (two GPUs):
bin/bun-engine build
CARDS=0 bin/bun-engine cluster --rpc <laptop LAN address>:50052 --mtp --dry-run      # check: an "RPC0" line with the laptop's GPU
CARDS=0 bin/bun-engine tune --rpc <laptop LAN address>:50052                         # also measures without the laptop
```
With `--rpc` the other GPUs (the laptop too) hold fixed layers with their experts, and only the main GPU caches experts, so that no expert
crosses the network. The link has no login and no encryption: ask the human before opening the port, trusted LAN only.
A report of crashes with MoE offload on this laptop type is open in llama.cpp (issue #33480): run a long test before relying on it.

### 7b. Old alternative: bun-engine's own CUDA shard (experimental, not recommended)

Note: `AGENTS.md` states "No GPU dependency, strictly CPU + FPGA". The GPU shard is off by default (`-DBUN_ENGINE_CUDA=OFF`) and nothing else depends on it; do not enable it unless the human asks.

Needs `nvcc` and a sm_75 card (GTX 1660 family; other cards: set `-DCMAKE_CUDA_ARCHITECTURES=<sm>`). **Never compiled or run
on a GPU so far**: expect first-build errors and report them verbatim.

GPU only, no boards yet (host + GPU; `--gpu` without `--fpga`):

```bash
bin/bun-engine build-host -DBUN_ENGINE_CUDA=ON
BACKEND=gpu scripts/start_server.sh fg
```
At start-up it prints `[gpu] balance: host ... GPU ... -> share ...` (it measures both and balances the row split so they
finish together; `GPU_SHARE=0.8` forces a fixed share). Boards later: see below.

With boards (the GPU is an additional shard):

```bash
bin/bun-engine build-host -DBUN_ENGINE_CUDA=ON
build-linux/fpga_pack_weights ... --out-dir runs/fpga-images-rebal --cards 3 --gpu-weight 5
GPU=1 CARDS=3 GPU_WEIGHT=5 scripts/start_server.sh fg
```

Limits: results are not bit-identical to host-only (about 1e-3 on GPU rows); the planner aborts when the GPU slices do
not fit the VRAM budget (lower `GPU_WEIGHT` or set `--gpu-vram-mb`). Details: `docs/gpu-pool.md`.

### 8. Optional: systemd service

The unit file expects the repo at `/opt/bun-engine`. Ask first, then:

```bash
sudo cp -r "$ROOT" /opt/bun-engine            # or symlink
sudo cp scripts/bun-engine-server.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now bun-engine-server
systemctl status bun-engine-server --no-pager
```

Configure through `Environment=` lines (override with `systemctl edit bun-engine-server`): `PORT`, `HOST`, `API_KEY`,
`CTX`, `CARDS`, `GPU`. The unit runs `setup_linux_fpga.sh` before the server (the `-` prefix ignores its failure on
machines without a board).

### 9. Troubleshooting

| Symptom | Likely cause / action |
|---|---|
| `clang++: not found`, or cmake picks gcc | Install clang; pass `-DCMAKE_CXX_COMPILER=clang++` on a **fresh** build dir. |
| Segfault in JIT tests | Must not happen: JIT is called through `ms_abi` (`jit_abi.hpp`). Report with the failing test name; do not change the ABI. |
| `model not found` (rc 2) | Model path wrong: set `MODEL=/path/file.gguf` or put it in `models/qwen4-ternary/`. |
| Very slow first tokens | Model on HDD or cold page cache. Move to SSD; wait for warm-up. |
| `IOMMU inactive` | VT-d off in BIOS or kernel lacks `intel_iommu=on`; needs a reboot (human). |
| `no 1172:E003 device found` | Bitstream not loaded / no warm reboot after loading / board not seated. |
| `image cache ... not usable` | Images made with other settings, another model or another number of boards. `bin/bun-engine board pack` again; it still runs, but starts slowly. |
| `planned weight slices exceed the VRAM budget` | Lower `GPU_WEIGHT` or raise `--gpu-vram-mb`. |
| `mlock` / pinning warnings | Raise `LimitMEMLOCK` / `ulimit -l`. |
| `strata build` on a GTX 16: `multiple definition of tu11x_m16n8k8_f16_call` | A checkout from before the fix (pull request 29): `git pull`, then `bin/bun-engine strata build` again. |
| `STRATA_EXPERIMENTAL_SM60=ON` in the build of a GTX 1660, which is sm_75 | Correct. The name is Strata's: a switch that its setup sets for every CUDA 12 toolkit. It allows older cards and extra kernels. The architecture comes from `CMAKE_CUDA_ARCHITECTURES`; the build log shows `compute_75,sm_75`. |
| `strata setup` wants to download 28 GB although the files are there | It names the folders it looked in. `Q4_MODELS=/folder bin/bun-engine strata setup`, where the folder holds `UD-IQ3_XXS/` with both files ([installation](#1-qwen4-on-a-gtx-1660-16-gb-ram-256k-window)). |
| `pkill -f "strata tune"` ends your own shell (exit 143) | It matches itself: `pkill -f "strata[.]py tune"`. |
| Strata: `lost host child is still present` in a container | A killed server is left as a zombie: `docker restart NAME`, and start containers with `--init` ([Docker](#11-docker-linux-host-only)). |

- **Strata seems to hang while it reads a long prompt** (`reading the prompt: 16,896 of 47,912 tokens`, the same count for 30 s, [#43](https://github.com/BenediktChlopik/bun-engine/issues/43)): by the engine's source it is not stuck. It
  reports a piece only when the whole piece is done, up to 8,192 tokens at a time, and a GTX 1660 reads about 130 to 155 new tokens a second: 30 to 60 s for one piece, about 3.5 minutes for the
  31,016 new tokens there. Since 29 December the line goes on meanwhile: `(this piece for 20 s, by now about 19,900; ...)`, an estimate ([patch 10](patches/strata/README.md); get it with
  `bin/bun-engine strata setup`). **Reading is not faster by it.** Under 10 s for 31,000 tokens would take 3,100 tok/s, which this card is far from. What can shorten the wait:
  - `bin/bun-engine strata tune --prompt` searches the fastest reading for this card; on a GTX 16 build first (`strata build`), so that patches 07 to 09 take part. Their speed is not measured.
  - RustingStrata: 343 to 366 tok/s were reported on a GTX 1660, perhaps partly from its cache ([numbers](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)).
  - Keep the start of the prompt the same, so that it stays cached: no clock or changing list at the top of the system prompt.
  - `--prefill 2048` gives a report about every 15 s; the whole prompt may take longer. `STRATA_PF_WAVE` and `--chunk` are RustingStrata's and do nothing here.

### 11. Docker (Linux host only)

The image holds the binaries, not the model. Needs Docker on a Linux host (`docker build` compiles inside; the host CPU needs AVX2).

```bash
docker build -t bun-engine .                                   # host-only
docker run --rm -p 8080:8080 -v /path/to/models:/models:ro bun-engine
curl -s localhost:8080/v1/models                               # verify
```
GPU only (host + NVIDIA, needs nvidia-container-toolkit on the host):
```bash
docker build -t bun-engine-cuda --build-arg BASE=nvidia/cuda:12.4.1-devel-ubuntu22.04 --build-arg CUDA=1 .
docker run --rm --gpus all -e BACKEND=gpu -p 8080:8080 -v /path/to/models:/models:ro bun-engine-cuda
```
FPGA boards (after section 6 on the host: boards bound to `vfio-pci`, images packed): pass the VFIO devices through.
```bash
docker run --rm -p 8080:8080 -v /path/to/models:/models:ro -v $PWD/runs/fpga-images-rebal:/fpga-images:ro \
  --device /dev/vfio/vfio --device /dev/vfio/<group> --ulimit memlock=-1 --cap-add IPC_LOCK \
  -v /sys/bus/pci:/sys/bus/pci:ro -e BACKEND=fpga bun-engine
```
Settings are the same env vars as `scripts/start_server.sh` (`-e CARDS=3 -e GPU=1 -e GPU_SHARE=auto -e API_KEY=...`).
Notes: the server listens on 0.0.0.0 inside the container, so set `API_KEY` before publishing the port beyond localhost.
Hugepages / the host's IOMMU setup stay on the host. **The image was written but not built or run in this session**; report the first build error verbatim.

**A long-running container for Strata** (reported by gredo11dev from Unraid, [#26](https://github.com/BenediktChlopik/bun-engine/issues/26); not
reproduced here):

- Start it with `docker run --init ...`. Without an init that collects ended processes (`sleep infinity` as the first process), a killed server
  stays as a zombie and Strata refuses to start ("lost host child is still present"). Stop it with `strata launch --stop`, not `kill`;
  `docker restart NAME` clears the zombies.
- `docker exec -d` after your SSH session has ended can fail with `runc-process...: no such file or directory` or a misleading
  `"python3": executable file not found`, because the host removed `/run/user/0`. Keep the session open, or run `loginctl enable-linger root`
  on the host (not tried on Unraid; whether it survives a reboot there is open).
- What worked for the reporter: a loop on the host that keeps the folder, after which a detached start worked at the first try:
  `nohup bash -c 'while true; do mkdir -p /run/user/0; chmod 700 /run/user/0; sleep 2; done' >/dev/null 2>&1 &`
- Not looked at: the Docker daemon's log (`journalctl -u docker`) for the exact path of the error.

### 10. What to report back to the human

1. Which sections you completed and the output of every check.
2. What was NOT verified (anything FPGA / GPU / tok/s unless you ran it on real hardware).
3. For a server that failed: the output of `bin/bun-engine logs NAME`.
4. Exact versions: `clang++ --version`, `cmake --version`, kernel (`uname -r`), `git rev-parse HEAD`.
5. Any deviation from this guide and why.

### 12. Reference: speed, FPGAs, users

Background for people; an agent installing the software can skip it. All tok/s figures are estimates unless marked as measured.

Runs Qwen4-35B-A3B on a used RTX 2060 or GTX 1660, on both together, or with old Microsoft FPGA 1768 boards.
Also runs [Muse Glimmer 1.5 30B](docs/muse.md).

**Status:** tested only in simulation so far. No real GPU, board or model file has been used with this fork yet.

> **UD-IQ3_XXS with FPGAs:** the bitstream refused one matrix size of this path. Fixed in simulation, not tested on a real board ([details](docs/muse.md#experts-of-ud-iq3_xxs-on-real-boards)).

#### Which setup fits?

- **One or two GPUs:** [`strata`](#start), the fastest by estimate: 55-79 tok/s with both cards, 69-98 for code
- **GPUs + one board:** `dual --strata`, chat on the GPUs, a second model on the board at the same time
- **Several people, one model:** `serve --users N`, everybody gets the same share of the speed
- **GPUs and boards in the same chat:** `cluster --mtp` with `CARDS=1`, slower than `strata` without a board; not tested on a real board
- **Muse Glimmer 1.5 30B:** `muse`, a dense model; FPGAs help only with the Q4_K file (`download muse-q4k`). One RTX 3060: the ternary hybrid
  is the main path ([steps](#muse-ternary-on-one-rtx-3060-12-gb-the-main-path-for-muse)); other choices are Q4_K and
  [the 3-bit file](docs/muse.md#one-rtx-3060-alone) (`download muse-iq3`)
- **Only boards:** `start_server.sh`, works without a GPU, with the weaker AitherZeal model

Not sure? Start without FPGAs and let `strata tune` find the settings ([Start](#start)).

**Only one board?** It does not speed up a single chat on two GPUs noticeably. Use it as a second server ([why](#what-the-fpgas-are-good-for)).

#### Speed estimates with a 256K window (tok/s)

> **Estimates, not measurements.** UD-IQ3_XXS (3-bit). They assume enough RAM for the experts: with the 16 GB of the target PC, expect Qwen4 to be slower.

**Strata, no FPGA**

| GPU | New chat | Code | Window full | Code, full |
|---|---:|---:|---:|---:|
| **RTX 2060 + GTX 1660** | **55-79** | **69-98** | 48-69 | 60-86 |
| RTX 3060 12 GB alone | 54-77 | 67-96 | 47-67 | 58-83 |
| RTX 2060 | 43-62 | 54-77 | 39-55 | 48-69 |
| GTX 1660 | 34-48 | 42-60 | 30-43 | 37-54 |

- Nobody has published a run with these cards. A laptop RTX 3060 (6 GB, about as fast as a 2060) reached 54-75
  ([report](https://github.com/niko1221/strata/issues/9394)). `benchmarks/estimate_strata.py` prints the calculation.
- A full 256K window costs about 13 %: only the last 32K tokens stay on the card, and only part of the window is read per word.
  `strata tune` tries the speed switches; `--kv q4_0` halves the window's memory and changes answers a little.

**llama.cpp** (needed for boards in the same chat) on both cards: about 37-47 tok/s without boards, 45-57 with them (never run on real boards).
All llama.cpp and AitherZeal tables: [the plan](#speed-details).

These tables are about output. **Input** is only measured, not estimated: [speed summary](#speed-summary-current-estimates).

- Code is faster only with `--mtp` (1.93 instead of 1.74 accepted tokens per step). All other rows are the same for code.
- **†** Needs our patch; never run. The FPGA paths are tested only in simulation. A 4th board does not help UD-IQ3.
- A long prompt takes a while (213K tokens: about 14 minutes on a 6 GB card, Bantam); later turns reuse it.
- **PCIe slots:** a GPU plus 3 boards needs 4, two GPUs plus 4 boards need 6.

**Muse Glimmer 1.5 30B** (ternary files, llama.cpp, 16K window, no drafting, chat and code alike; the boards cannot take these files)

| GPU | Hybrid | Pure ternary |
|---|---:|---:|
| **RTX 3060 12 GB** (target PC) | **22-23** | **~34** |
| RTX 3060 + GTX 1660 or RTX 2060 | ~25 | ~34 |
| RTX 2060 + GTX 1660 | 9-12 | ~23 |
| RTX 2060 | 3-6 | 6-10 |
| GTX 1660 | 3-5 | 5-9 |

With an RTX 3060 and an RTX 2060 the better **Q4_K** file (`download muse-q4k`) fits the two cards: about 18 tok/s.
One to four boards change none of the Strata and ternary figures (with both of RTX 2060 + GTX 1660: Strata 55-79 chat and 69-98 code, Muse 9-12
and ~23). A new FPGA core (not finished) with 4 boards: 56-73 chat, 112-146 code.

#### What the FPGAs are good for

**With today's bitstream they do not make a single chat much faster.** They compute only the experts (5-9 ms of a 30-37 ms token) and take turns
with the GPU. A [new core](#new-fpga-core-the-whole-model-on-the-boards) is in work.

**A second user or background agent:** `dual --strata` runs one server on the GPUs and one on the boards.

| Estimate, new chats | GPUs (Strata) | Boards (AitherZeal) | Together, at most |
|---|---:|---:|---:|
| **1 board** | 55-79 | 15-21 | 70-100 |
| 2 boards | 55-79 | 18-24 | 73-103 |
| 3 boards | 55-79 | 20-27 | 75-106 |
| 4 boards | 55-79 | 22-28 | 77-107 |

- Boards and CPU compute every matrix together. With one board and all of an i7-5820K the original project measured 20-21 tok/s. Here the boards get half of
  the CPU, counted as 60 to 100 % of that one.
- **`board pack` and `board tune`** divide the work so that neither side waits: with half of that CPU's speed 13 instead of 11 tok/s (estimate; the
  [model](docs/multicard.md#speed-estimate) is within 4 % of nine settings measured on a real board).
- Both servers share CPU and RAM (about 43 GiB), so the sums are upper limits. AitherZeal answers worse ([comparison](docs/faq.md#is-this-a-1-bit-model-how-good-is-it)).

**Muse Glimmer 1.5 30B**: ternary hybrid 9-12 tok/s on two GPUs (boards not usable). With the Q4_K file the boards help: 3-5 tok/s without
boards, 5 with one, 9 with four
([details](docs/muse.md)).

**A faster GPU instead?** Others report [155-314 tok/s](https://github.com/feveromo/qwen4-3090) on a used RTX 3090 (about 925 EUR, December 2026).

Research: [first round, German](<research_notes/Mehr Nutzen für die FPGAs/bericht.md>) ·
[uses for the boards](<reports/FPGA uses in the inference engine.md>) ·
[architectures for speed and sharing](<reports/FPGA architectures for throughput and sharing.md>)

#### Start

| | Needed |
|---|---|
| System | x86-64 Linux (built on Ubuntu 24.04), CPU with AVX2 |
| GPU | NVIDIA RTX 20 / GTX 16 or newer, driver 525.60.13 or newer, CUDA 12 toolkit |
| Tools | clang 17 or newer, cmake, ninja, git, Python 3, aria2 |
| RAM | 16 GB (target, tight for Qwen4: parts are read from the SSD); about 43 GiB for `dual` |
| Disk | SSD with ~28 GB for UD-IQ3_XXS, 23.5 GB for AitherZeal, 11.7 GB for Muse |

##### GPUs: Strata, if you do not want the [standard engine](#rustingstrata-the-third-engine)

[Strata](https://github.com/Niko1221/Strata) (MIT) is an engine written for this kind of model. This repository fetches a fixed version of it, unchanged, and
starts it with settings for small cards: the faster card computes the model, the slower one holds experts or takes over some layers.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
bin/bun-engine download UD-IQ3_XXS       # ~28 GB
bin/bun-engine strata setup              # engine and prepared model, ~20 GB more; no CUDA toolkit needed
bin/bun-engine start qwen --engine strata    # 256K window, http://127.0.0.1:8080/v1

bin/bun-engine stop qwen                 # tune needs the card free
bin/bun-engine strata tune               # about an hour: tries cards, drafts and speed switches, keeps what is faster
bin/bun-engine strata check              # do the chosen switches leave the answers unchanged?
bin/bun-engine start qwen --engine strata    # starts with the tuned settings
CARDS=1 bin/bun-engine dual --strata     # or, with qwen stopped: the same with one board as a second server on port 8081
```

Needs driver 580 or newer, 16 GB of RAM (what does not fit is read from the SSD: slower, not measured) and an SSD. Everything is in `runs/strata`; deleting that folder removes it.
Every step with its check: [this guide](#7a-nvidia-gpus-with-strata-recommended-for-gpus).

##### GPUs: llama.cpp

```bash
scripts/gpu_driver.sh                    # checks card, driver and toolkit
bin/bun-engine build                     # llama.cpp and the boards' plugin
bin/bun-engine download UD-IQ3_XXS       # ~28 GB
bin/bun-engine download dflash2          # small draft model (optional)

CARDS=0 bin/bun-engine tune --ctx 262144      # tries the settings, keeps the fastest (CARDS = number of FPGAs)
runs/bantam/start-tuned.sh               # starts that one
```

`tune` tries both engines, where the experts live, `--mtp` and DFlash2, how much the CPU takes over, the CPU socket and the prompt
block size. Every try loads the model again, so it takes a while. For one of two GPUs: `CUDA_VISIBLE_DEVICES=0`.

##### By hand

```bash
CARDS=0 bin/bun-engine run --quant UD-IQ3_XXS --ctx 262144                  # one GPU
CARDS=3 bin/bun-engine run --quant UD-IQ3_XXS --ctx 262144                  # one GPU + 3 FPGAs
CARDS=0 bin/bun-engine cluster --ctx 262144 --mtp                           # two GPUs
CARDS=1 bin/bun-engine cluster --ctx 262144 --mtp                           # two GPUs + 1 FPGA
CARDS=4 bin/bun-engine dual --ctx 65536 --mtp                                # GPUs on port 8080, 4 FPGAs as a second server on 8081
CARDS=4 bin/bun-engine start muse --ctx 16384                                # Muse Glimmer 1.5 30B, first: download muse
bin/bun-engine bench http://127.0.0.1:8080 --with http://127.0.0.1:8081      # both alone, then at the same time
bin/bun-engine bench                                           # tok/s of the running server; please open an issue with yours
bin/bun-engine bench --fill 200000                                           # the same behind a nearly full window (takes long)
```

The server speaks the OpenAI API on `http://127.0.0.1:8080/v1`:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":64}'
```

To run it as a service or in a container: [systemd](#8-optional-systemd-service), [Docker](#11-docker-linux-host-only).

##### Several users

```bash
bin/bun-engine users add anna                                             # prints anna's key; one per person
CARDS=0 Q4_HOST=192.168.1.10 bin/bun-engine serve --users 4 --mtp         # your LAN address; port 8080
```

Everybody uses `http://192.168.1.10:8080/v1` with their own key (OpenAI API).

- Everyone gets an equal share. The speed is shared, not multiplied; measure with `bin/bun-engine bench --users 4`.
- `serve --muse --users 4` does the same with [Muse Glimmer](docs/muse.md#several-users). With the Q4_K file the boards make the total grow with the users.
- While someone sends a long text, the others keep about half their speed (simulated: 55 % instead of 12 %).
- `--ctx` is per person (default 16384). Trusted LAN, VPN or HTTPS proxy only: there is no encryption.
- After an update run `bin/bun-engine build` again.

##### FPGAs

1. Get the bitstream: it is not in this repository, but in the [original project's releases](https://github.com/flufy3d/TritFabric/releases)
   as `tf_shell-175MHz.sof.zip`. Load `tf_shell.sof` into every board over JTAG, then reboot warm. Our scripts never program a board
   ([FAQ](docs/faq.md#the-fpga-1768-card)).
2. Turn on VT-d and "MMIO above 4 GB" in the BIOS and add `intel_iommu=on iommu=pt` to the kernel command line.
3. `sudo scripts/setup_linux_fpga.sh` hands the boards to the server. Every board must show `link 8.0 GT/s PCIe x8`.
4. **Muse** needs nothing more: its weights are sent to the boards at every start (Q4_K file only). Qwen4 UD-IQ3_XXS works the same way.
5. **`dual` and boards without a GPU** need AitherZeal and images made for your CPU:

   ```bash
   bin/bun-engine board rank        # optional, 5 to 10 minutes: which experts do your texts use? Worth 1 to 4 %
   bin/bun-engine board pack        # measures the CPU, writes about 5.5 GB per board
   bin/bun-engine board tune        # measures the real board, corrects the shares, keeps what is faster
   ```

Every step with its check: [FPGA setup](#6-optional-fpga-1768-boards) ·
[`dual`](#two-servers-gpus-and-boards-side-by-side-dual).

##### Laptop as a third GPU

For example a Legion 5 with RTX 2060: `bin/bun-engine worker <its address>` there, `--rpc <address>:50052` here
([steps](#a-laptop-with-a-gpu-as-second-machine-eg-lenovo-legion-5-rtx-2060-6-gb)). It can also make things slower, so let
`tune --rpc ...` compare. The link has no login and no encryption: trusted LAN only.

#### How it works

The model has 10,240 small "expert" networks and uses 8 per layer for each token. The GPU computes everything else; the experts sit on the GPUs,
in RAM or in the FPGAs' memory.

What this fork adds to [TritFabric](https://github.com/flufy3d/TritFabric):

- GPU support through [Bantam](https://github.com/BenediktChlopik/bantam) (unpatched submodule) and Strata for RTX 20 / GTX 16.
- 3-bit models on the FPGAs without a new bitstream; the weights change a little
  ([numbers](docs/bantam.md#ud-iq3_xxs-and-other-ordinary-quants)).
- Several boards and GPUs for one model, planned automatically.
- Linux (VFIO), several users (`serve`) and two servers side by side (`dual`), the boards' one fitted to your CPU (`board`).

#### Measuring and analysis tools

```bash
bin/bun-engine bench --runs 3 --german --json result.json      # median and range, draft acceptance, every run saved
bin/bun-engine measure muse                                    # start, measure and stop one setting after another; also "qwen"
bin/bun-engine cpu-speed                                       # how fast the CPU can help the boards
python3 benchmarks/cache_sim.py sim TRACE --cache 22%             # expert cache policies on a router trace (docs/bantam.md)
python3 benchmarks/count_launches.py --help                       # GPU kernel launches per token, without a GPU
python3 benchmarks/estimate_bitstream.py                          # what a new FPGA bitstream could gain
python3 benchmarks/estimate_strata.py                             # speed model for Strata, compared with published runs
bin/bun-engine board table                                     # the boards' own server: slower and faster CPUs, 1 to 4 boards
bin/bun-engine lora compare tasks.jsonl --json result.json     # tasks with and without a LoRA adapter (docs/lora.md)
```

Which drafts work together with the boards: [table](docs/bantam.md#which-combinations-work-binbun-engine-cluster).

#### Problems?

- **`tune` prints `failed` for a setting:** normal for settings that do not fit; the last log is `runs/bantam/tune.log`
- **Out of GPU memory:** smaller `--ctx`, or use less of a card: `cluster --vram CUDA0=5000`
- **Very slow answers:** model on a hard disk or too little RAM: use an SSD, close other programs
- **`no 1172:E003 device found`:** bitstream not loaded, or no warm reboot afterwards
- **`IOMMU inactive`:** VT-d is off or the kernel option is missing
- **`dual`: the GPU server gets much slower:** fewer CPU cores for the boards: `--board-cores N`, the same number for `board pack`
- **`image cache ... is not usable`:** `bin/bun-engine board pack` again, and start with the same `CARDS`

More: [troubleshooting](#9-troubleshooting).

#### More

[GPU + FPGA in detail](docs/bantam.md) · [Muse Glimmer](docs/muse.md) · [several boards](docs/multicard.md) · [Linux port](docs/linux.md) · [own server](docs/server.md) ·
[FAQ](docs/faq.md) · [architecture](docs/architecture.md) · [answer quality](reports/quality-benchmarks.md) ·
[original README](https://github.com/flufy3d/TritFabric/blob/226e6eb/README.md)

**Credits:** [flufy3d/TritFabric](https://github.com/flufy3d/TritFabric) (engine, FPGA design),
[mohamed-rabee3/bantam](https://github.com/mohamed-rabee3/bantam) (35B on a 6 GB card), the Qwen team,
[Aitherium](https://github.com/Aitherium/aitherkvcache), Unsloth, llama.cpp, Xbyak. MIT ([LICENSE](LICENSE)); third-party parts keep
[their own licenses](third_party/README.md).

</details>

## 📊 Dashboard and command line

<details>
<summary><b>Command guide and web page</b></summary>

Seven commands cover everyday use; `MODEL` is `qwen`, `muse`, `embed`, `speak`, `aitherzeal` or a GGUF file. The older commands still work
(`bin/bun-engine help --all`). Tested with stand-ins, **not on a card**.

```bash
bin/bun-engine                  # status: what runs, what is installed, what limits this PC
bin/bun-engine get muse         # download and prepare; asks first. Without a model: the list
bin/bun-engine start muse       # without a model: the web page
bin/bun-engine stop             # everything, or: stop muse
bin/bun-engine logs muse -f
bin/bun-engine bench muse       # tok/s; --report: all measuring steps; --tune (qwen, cluster)
bin/bun-engine pool             # several models: what is loaded; add, load, unload, swap, remove, plan, mode
```

Everything runs through one tool, `bin/bun-engine`. The dashboard is its web page: it shows what runs and starts and stops it. Building,
downloading, tuning and measuring stay in the terminal.

### Command line guide

```bash
export PATH="$PWD/bin:$PATH"      # once per shell, in this folder (NixOS: inside nix-shell)
bun-engine help                   # every command
bun-engine help strata            # more about one
```

A server runs either **in this terminal** (`bun-engine muse ...`, Ctrl-C ends it) or **in the background**:

```bash
bun-engine start qwen             # returns when it answers
bun-engine status                 # what runs, and where
bun-engine logs qwen -f           # its output
bun-engine stop                   # everything; or: stop qwen
```

**Qwen4 on the GTX 1660:**

```bash
bun-engine hardware               # what on this PC slows it down
bun-engine download UD-IQ3_XXS    # ~28 GB
bun-engine rusting build          # needs Rust 1.95 and the CUDA toolkit
bun-engine rusting tune --quick   # tries settings, keeps the fastest
bun-engine start qwen             # http://127.0.0.1:8080/v1
bun-engine bench                  # tok/s of the running server
```

| Server (`start NAME`) | Port | What it is | Needs first |
|---|---:|---|---|
| `qwen` | 8080 | Qwen4 on RustingStrata | `download UD-IQ3_XXS`, `rusting build` |
| `muse` | 8080 | Muse Glimmer | `build`, `download muse` |
| `bantam` | 8080 | llama.cpp (Bantam) with FPGA boards: `--quant UD-IQ3_XXS` | `build` (CUDA), `download` |
| `cluster` | 8080 | one model on several GPUs and boards | `build`, `download` |
| `ternary MODEL` | 8080 | a ternary GGUF | `ternary build`, `ternary download ORG/REPO` |
| `fpga` | 8080 | bun-engine's own engine, on FPGA boards or the CPU ([the fourth engine](#fpga-the-fourth-engine)) | `build-host`, its model |
| `embed` | 8081 | embeddings | `build`, `download embed` |
| `speak` | 8082 | text to speech | `speak setup`, `download neutts` |
| `diet` | 8088 | long chats, shortened, in front of a running model ([how](#context-diet)) | `build`, `download embed`, a model that runs |
| `pool` | 8000 | several models behind one address | `pool add NAME` |

Servers on port 8080 run one at a time, or give the next one `--port N`.

| To do this | Commands |
|---|---|
| See a plan without starting | `start NAME --dry-run` for `muse`, `qwen`, `bantam`, `cluster`, `fpga` |
| Fetch models | `download NAME` (`help download` lists the names) |
| Build | `build`, `build-glimmer15`, `build-host`, `strata build` |
| Tune and measure | `strata tune`, `tune` (cluster), `bench [URL]`, `measure muse\|qwen`, `cpu-speed` |
| Several models | `pool`, `pool add\|load\|unload\|use\|switch\|swap\|remove`, `pool mode\|group\|ungroup\|reload\|example\|plan\|up` |
| Share with others | `serve --users N`, `users add\|remove\|list`, `worker ADDRESS` |
| FPGA boards | `split-model`, `pack`, `check`, `layers`, `board pack\|tune\|plan`, `dual` |
| Extras | `lora`, `trunk4`, `update` |

Settings come from the shell, for example `CARDS=0` (no FPGA board) or `Q4_HOST`: `bun-engine help run` lists them.

**Coming from `scripts/bantam.sh`?** It is gone. Put `bin/bun-engine` in its place; the commands kept their names, only `model` is now
`split-model`. Old `start-tuned.sh` files are updated at the next run.

### The dashboard (web page)

```bash
bun-engine web                    # prints the link: http://127.0.0.1:8090/#...
bun-engine stop web
```

![The dashboard: the servers, the pool with Qwen4, a copy of it and Muse, the last command and a log](docs/media/web-ui.png)

*Example data: stand-in servers and a made-up GTX 1660, not a real run.*

- **Top:** the video memory of each card.
- **Servers:** every server of the table above, with a field for your own options, **Start**, **Stop** and **Log**. **Check** shows the plan without starting.
- **Pool:** start, stop, reload its file. Add models (also a copy of one), load, unload, switch and remove them. **Run these** loads the picked ones and unloads the rest, after a question.
- **Card pools:** name a group of cards and use it for models.
- **Below:** the hardware report, what the last command answered, and the logs.
- **Updates with the tool:** the page is built from the command table of `bun-engine`. After `git pull` the running web server and an open page follow by themselves.
- **This PC only.** From another one, run `ssh -L 8090:127.0.0.1:8090 USER@THIS-PC` there and open the same link.
- The part after `#` is the key: whoever has the link can start and stop servers and set their options. Do not pass it on.

[More about it](#bun-engine-start-stop-status-and-a-web-page)

</details>

## 🧱 Several models: the pool

<details>
<summary><b>Pool commands</b></summary>

One address for several models, each on its own GPUs, boards and CPU cores. Models are added, loaded, unloaded and swapped while the pool runs.
Each model has an engine: **`rusting`** (Qwen4 and Muse, the standard), `strata`, `cluster` and `muse` (Qwen4 and Muse on llama.cpp: `--llama`), `ternary`, `fpga` or `board`; engines can be mixed in one pool.
One RTX 3060 holds one of the two big models at a time, so add the second one with `--off` and switch. Tried with stand-ins and a tiny model, not
on a card.

```bash
bun-engine pool add muse --gpus 0 -- --ctx 16384
bun-engine pool add qwen --gpus 0 --off   # in the list, not loaded
bun-engine start pool                      # http://127.0.0.1:8000/v1, "model": "muse"
bun-engine pool switch qwen               # unloads muse, loads qwen; the address stays
bun-engine pool swap qwen muse             # and back: frees the card first, then loads
bun-engine pool                            # what there is and what is loaded
```

`pool` manages all of it; the older `model ...` words still work and print the new form.

**The engine of Qwen4 in the pool.** A name starting with `qwen` gets RustingStrata by itself (first: `bun-engine rusting build`); any other name needs `--engine rusting`. Options after `--` go
to the engine:

```bash
bun-engine pool add qwen --gpus 0                               # RustingStrata, with what "rusting tune" found
bun-engine pool add qwen --gpus 0 --llama                       # llama.cpp (first: build)
bun-engine pool add qwen --gpus 0 --engine strata               # the ready-made Strata (first: strata setup)
bun-engine pool add qwen --gpus 0 --engine strata -- --own      # our own build with its patches (first: strata build)
bun-engine pool add coder --engine rusting --gpus 0             # another name, same engine
bun-engine pool add muse --gpus 0                               # Muse on RustingStrata; on llama.cpp: --llama; on Strata: -- --strata
bun-engine start pool --llama                                   # only this time: every model that writes text on llama.cpp, the file stays
```

The `add` lines are alternatives for one card, not several models at once. [All differences](#pool-engines). On a GTX 1660, `--own` is what turns on patch 08 of Strata ([plan](#1-more-toks-on-the-gtx-1660)).
The commands were checked with stand-in servers, **not run with a real engine**.

**Several Qwen4 on one card:** a copy has its own name but shares the loaded model. No second copy of the model; on RustingStrata the names take turns.

```bash
bun-engine pool add qwen-agent --like qwen   # a second Qwen4 name
bun-engine pool use qwen qwen-agent          # run exactly these, unload the rest
```

With more cards each can also get its own Qwen4 (`--quant`, `--label`): [how](#several-qwen4-models).

### One build for all PCs

**An engine is compiled once, on one PC, and the others of the pool take the finished program.** No command of its own, `rusting build` does it:

- **Another PC has this version:** it comes from there through SSH, nothing is compiled.
- **No PC has it:** it is compiled here, and every other PC that lacks it gets it.
- **A start** (`start rusting`, `start pool`, `cluster --rusting`) takes it from another PC too, if it is missing here or older than the repository asks for. It never compiles.

After an update: `git pull` on every PC, then `bin/bun-engine rusting build` on one of them. The same holds for llama.cpp with `bin/bun-engine build`.

- **Which PCs:** the one of `cluster --rusting me@laptop` (remembered at the first start), and those whose address is in the pool (`url`, `remote`). `ssh ADDRESS true` has to work without a question
  (`ssh-copy-id`; another user name there: `~/.ssh/config`), and the repository has to be in `~/bun-engine` there (cluster: or in `--repo DIR`). A PC that does not answer is left out after 5 seconds.
- **Different cards are no problem:** RustingStrata compiles its GPU code when it starts, llama.cpp's fits every card from the GTX 10 on. **With other PCs the CPU part** is made for every CPU with AVX2 (Intel
  since 2013, every Ryzen) and not for one model; if that costs speed is not measured. A PC alone compiles for its own CPU, as before.
- **The same kind of Linux:** a program from NixOS does not start on Ubuntu, nor the other way round, and llama.cpp needs the same CUDA version. That PC keeps what it has, and the message says so. `rusting build --again` compiles
  there in any case.
- **What is checked before the old program is replaced:** same commit of the engine and same patches, CPU, and that it starts. A server that runs goes on with the old one until it is started again.
- **Not shared:** Strata (its setup downloads a finished engine), the library and the plugin for FPGA boards (`build --again` makes the plugin). `rusting tune` stays a matter of each PC.
- **Security:** programs go from one PC to the other. Whoever controls one of them controls the others' engine: only PCs of your own.
- **Never run between two PCs or with a real engine.** The check with stand-ins for ssh, the compiler and the engine passes (`tests/bantam/binaries_check.py`).

### The gaming PC helps while nobody plays

An RTX 3060 in another Linux PC joins the pool of this one. **While nobody needs that card it answers, as the faster one. When a game starts there, the model leaves the card and the
GTX 1660 or RTX 2060 here goes on**, also in the middle of an answer. After the game the 3060 comes back by itself. One address for all of it: `http://127.0.0.1:8000/v1`.

**On the gaming PC** (Linux, NVIDIA driver; the model is about 28 GB to download, ask first):

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
bin/bun-engine download UD-IQ3_XXS                   # about 28 GB
bin/bun-engine rusting build                         # needs Rust 1.95 and the CUDA toolkit; check: a line starting with "built   :"
bin/bun-engine users add main-pc                     # prints a key: copy it
bin/bun-engine share run --dry-run                   # check: "the card is free"; with a game running: "needed by ..."
Q4_HOST=192.168.1.20 bin/bun-engine start share      # this PC's own address; check: "ready   :"
bin/bun-engine share status                          # check: "qwen answers" after a minute or two
```

Its firewall has to let the main PC in on port 8100 (with ufw: `sudo ufw allow from MAIN-PC to any port 8100 proto tcp`).

**On the main PC:**

```bash
bin/bun-engine pool add qwen --gpus 0                               # if it is not in the pool yet
bin/bun-engine pool remote qwen http://192.168.1.20:8100 --key KEY  # check: "answers :"
bin/bun-engine start pool                                           # if it does not run yet
bin/bun-engine pool                                                 # check: "first: http://192.168.1.20:8100, its card is free"
```

- **What counts as a game:** whatever Steam, Lutris or umu (Heroic, Bottles) start, from the first second. Also any program with 1.5 GB of video memory, or one that uses 15 % of the card
  twice in a row (`--load`), such as Blender. The desktop and an open browser do not count. `--game NAME` and `--ignore NAME` correct it.
- **What is freed:** the whole engine ends, so its video memory, RAM and CPU threads are free too. A running answer gets 5 seconds to finish (`--grace`).
- **To be safe with games that grab all video memory at once,** set this as the launch options in Steam: `/PATH/TO/bun-engine/bin/bun-engine share play %command%`. The game then starts only when
  the card is free.
- **By hand:** `share pause`, `share pause 90` (minutes), `share resume`. The model comes back 2 minutes after a game (`--after`).
- **At every login:** `mkdir -p ~/.config/systemd/user && Q4_HOST=192.168.1.20 bin/bun-engine share unit > ~/.config/systemd/user/bun-engine-share.service`, then
  `systemctl --user enable --now bun-engine-share`. Then without `start share`.
- **Two requests at once:** the 3060 takes one, this PC the other one.
- **Long chats:** what the 1660 has read, the 3060 has to read again. So a long chat stays here for some answers after a game and moves only when it pays off. Short ones move at once.
- **An answer that breaks off** goes on here from the last word, or starts again if there was no text yet. Not possible in the middle of a tool call or of JSON output: then the client gets an error
  and has to ask again.
- **Another engine there:** `start share --engine strata` (after `strata setup`) or `--engine muse` (Muse on llama.cpp); Muse on RustingStrata: `start share -- --muse`. The engine's own options go behind `--`. Use the same model on both PCs.
- **`pool remote qwen off`** ends it. The connection has a key but **no encryption**: only in your own network or through a VPN.

**Speed, estimated:** 54-77 tok/s on the 3060, against 33 tok/s that a user measured on a GTX 1660. **Never run with a real card, a real game or two PCs:** tested with stand-ins for the cards, the
engines and the game (`python3 tests/bantam/share_check.py`). How fast a real engine leaves the card is not measured; after 3 seconds it is ended by force.

### Two Qwen4 talk with each other

```bash
bun-engine rusting build                      # once; and the model: bun-engine download UD-IQ3_XXS
bun-engine get embed                          # once, for JEPA (640 MB)
bun-engine pool talk "Tea or coffee for the office?"
bun-engine pool talk --task "Write a bash script that backs up my home folder"   # one works, the other reviews, a result in the end
bun-engine pool talk --continue "And what about cocoa?"                          # the last one goes on, with a word from you
```

An empty pool is set up by itself: one loaded Qwen4 on [RustingStrata](#rustingstrata-the-third-engine) with two names, `qwen` and `qwen2`, and `embed` on one CPU core.
The first one brings ideas, the second one examines them (`--role-a`, `--role-b`), and the first one writes the outcome. `--turns 8`, `--words 120`, `--with A,B`.
`--join`: you can say something after each message. **Ctrl-C** brings them to an end with an outcome, a second one stops at once. Everything is saved in `runs/talk/`.

**Messages travel as vectors, not as text** ([patch 17](patches/rustingstrata/README.md) for RustingStrata). The engine gives one vector per token and takes them back in place of
token embeddings. A vector is half what was said and half the model's prediction of its own next input vector: JEPA's principle, predict the vector and not the word. You see
the text all the same. `--mix 0` to `100` sets the share of the prediction, `--text` sends text instead.

**They are checked before the first talk,** by themselves and once for each model (some minutes; again with `pool talk --check`): one model repeats word for word what the
other sent, and answers questions that only the message answers, also with a wrong message to see that it really reads. Not understood: first without prediction, then as text.

- **Expect no better answers.** In a [benchmark of December 2026](https://arxiv.org/abs/2612.03355) no way of passing latents came up to text. An older paper with vectors much like
  these ([CIPHER](https://arxiv.org/abs/2310.06272)) found 0.5 to 5 % more in debates.
- **It costs speed:** replies as vectors are written without MTP drafts, and each message is about 1 MB. Not with `--parallel`.
- **Only between copies of the same model.** Strata, Muse or an engine without the patch get text, and the talk says so.

**A second, small JEPA listens in between.** (Looked into again on 29 December: many replies fit a message, so the next one is hard to predict, and a [JEPA for text fell to chance level](https://arxiv.org/abs/2607.23531).
We found no work where one beats simple rules at spotting repetition. It stays as it is and is not extended.) Each whole message also becomes one latent (a vector from `embed`). A predictor guesses the latent of the next message, not its words:

- **Before a message:** if the expected answer was given already, the model is told to say something else, before it spends tokens on it.
- **After a message:** `[jepa: new, 55 % like an earlier one, 70 % as expected]`. Two messages without news get a push, one more ends the talk.
- **It learns from your talks** (`runs/talk/`, on this PC only) at every start, without a GPU. It speaks up after five talks, and only if it beats simple guesses on talks
  it did not learn from. Until then only repetition counts.

Two cards, a Qwen4 on each: `pool add qwen --card 0`, then `pool add qwen2 --card 1`. They take turns, so this is not faster.
**Tried with stand-ins only,** not with a real Qwen4 or `embed`. The patch is compiled, and its own code passes its tests, but **the engine never ran with it**; when a message counts as a repetition (0.9) is a guess.

The list is `runs/pools.json`; `bin/bun-engine pool up` runs the same file in the foreground. With two cards both can be loaded:

```json
{"gpu_pools": {"big": {"gpus": [0]}, "small": {"gpus": [1]}},
 "pools": {
  "qwen": {"engine": "rusting", "gpus": "big"},
  "muse": {"engine": "rusting", "gpus": "small", "args": ["--muse"]}}}
```

[All settings and commands](#hardware-pools-several-models)

</details>

## Speed summary (current estimates)

<details open>
<summary><b>tok/s per setup: measured where there is a figure, else estimated</b></summary>

<a id="pool-speed"></a>**The pool with its standard engine, RustingStrata** (`pool mode`, `start pool`). Nobody has measured the pool itself; these are runs of the engine alone, by others:

| Model in the pool | Card | Output tok/s | Input tok/s (reads a new prompt) | Status |
|---|---|---:|---:|---|
| **Qwen4** | GTX 1660 | **28-32** | 343-366 (22.5K tokens; perhaps partly from the cache) | [measured by a user](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december): 1.9.0, our file, 256K, 31 GiB RAM |
| **Qwen4** | RTX 2060 | **36**, 31 behind a long prompt | 275, a long prompt 416 | [measured by a user](#rtx-2060-measured): 1.9.1 with our patches 01-24, tuned, our file, 256K, laptop with **15.4 GB RAM** |
| Qwen4, 8 chats at once (`--parallel 8`), together | RTX 2060 | 129 | — | the same laptop |
| Qwen4 | RTX 3060 | 64-72 | — | [measured by others](#what-others-measured): 1.6.1, our file, 128K, 29 GB RAM |
| Qwen4 | one model on several cards (`bundled`) | — | — | not measured |
| Muse | any | — | — | never run ([limits](#rusting-muse)) |

- **16 GB of RAM:** measured on the RTX 2060 only, where 3.9 to 4.9 GB of swap were in use. On the other cards expect less.
- **Two names for one model** (`--like`) take turns and share its speed. **Two models at once** (`per-card`) also share the CPU and the RAM's bandwidth, so each is slower than alone; how much is not measured.
- **With `--llama`:** the Muse rows below, and for Qwen4 the [llama.cpp estimates](#speed-estimates-with-a-256k-window-toks).

**All engines:**

| Setup | Output tok/s, chat | Output tok/s, code | Input tok/s (reads a new prompt) | Status |
|---|---:|---:|---:|---|
| **Qwen4-35B-A3B, UD-IQ3_XXS, Strata (our build, tuned), 256K, GTX 1660 alone** | **33-34** | — | **154** (16K tokens) | [measured by a user](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december), 31 GiB RAM |
| **The same with RustingStrata 1.9.0** | **28-32** | — | 343-366 (22.5K tokens; perhaps partly from the cache) | [measured by a user](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december), 31 GiB RAM |
| **Qwen4-35B-A3B, UD-IQ3_XXS, RustingStrata 1.9.1 with our patches 01-24, tuned, 256K, RTX 2060 alone** | **36** (31 behind a long prompt) | — | **275**, a long prompt 416 | [measured by a user](#rtx-2060-measured), laptop, 15.4 GB RAM |
| The same on both cards or an RTX 3060 | — | — | — | not measured; [Strata estimates](#speed-estimates-with-a-256k-window-toks) |
| Muse Glimmer 30B on RustingStrata (`start muse`, the pool) | — | — | — | never run |
| Muse Glimmer 30B, ternary hybrid, 16K, no drafting, RTX 3060, llama.cpp (`--llama`) | 22-23 | 22-23 | — | estimate |
| Muse Glimmer 30B, pure ternary, the same | ~34 | ~34 | — | estimate |
| Muse 3-bit IQ3_XXS, one RTX 3060, llama.cpp | 21 | 146-202 (code rewrite, greedy, repeated text) | — | reported by 0xVirlx, not our build |
| Muse `--fast` (draft + IQ3_XXS, one 12 GB card), llama.cpp | — | — | — | not measured |
| Muse `--kv-host` at 256K, llama.cpp | — | — | — | not measured |

**Input and output:** input is the prompt that the model reads, output the answer that it writes. — means that nobody has measured or estimated it.

**GTX 1660:** all of this is from one [user](https://github.com/BenediktChlopik/bun-engine/issues/39)'s PC with 31 GiB of RAM; with 16 GB expect less. **Reading:** Strata reads a new prompt of 16,000 tokens at
154 tok/s, so it takes about 1:45 minutes. In a chat that goes on, only what is new is read: with 165,487 of 168,317 tokens known, the engine reported 310 tok/s.
RustingStrata 1.9.0 read 22,500 tokens at 366 tok/s with 7.7 GiB of RAM; whether that prompt was new to it is uncertain. Our build of it, with our
[patches](patches/rustingstrata/README.md), is not measured on this card; on an RTX 2060 it is ([numbers](#rtx-2060-measured)).
Also known are figures [reported by RustingStrata's testers](https://github.com/BenediktChlopik/bun-engine/blob/151837594e5508f46c89f0c30aa9cefa87aabdcd/third_party/rustingstrata/docs/SUPPORTED_GPUS.md) on a **GTX 1660 SUPER** with a smaller
file (Qwen4 UD-IQ2_XXS) and 32 GB of RAM: **46.8 tok/s**, and **54.1 tok/s** with `--mtp 1`. Do not compare them with the rows above.

Estimates for Strata and the Muse rows: [All speed tables](#speed-estimates-with-a-256k-window-toks) · [Muse details](docs/muse.md#expected-speed).

</details>

## 🚀 Speed

<details>
<summary><b>Where the time goes on a 6 GB card with 16 GB of RAM: the bottlenecks, in order</b></summary>

<a id="bottlenecks"></a>Qwen4 UD-IQ3_XXS with the 256K window on RustingStrata, for the two PCs it is planned for: **the laptop with the RTX 2060 and the server with the GTX 1660, each with 16 GB of RAM**
(the owner's word of 29 December 2026; the server's figures in the issues were measured with 31 GiB and do not carry over). Looked through on 29 December 2026: the reports of both
testers, the launcher, the tuner and the engine's source. **Nothing here was measured by us.** "Measured" means by the named person on their PC; the rest is calculated or read in the code.

| # | What holds it down | What is known | What removes it | State here |
|---|---|---|---|---|
| 1 | **16 GB of RAM, in both PCs.** About 12 GiB of the 17 GB file stay in RAM beside a 6 GB card; the system, containers or a desktop take 1 to 3 more. What does not fit is read from the SSD again: while it writes, and for the pieces of a prompt, of which one reads up to 11 GB at worst ([notes](research_notes/rustingstrata_three_cards/04-input-speed.md)). The server's SSD is a SATA one, about 0.5 GB a second | The laptop (15.4 GiB): 4 to 5 GiB of swap in use while it tuned, the same setting measured twice differed by 6 to 8 %, and it read 218 to 416 tok/s; another RTX 2060, whose owner reports 31 GB of RAM, read 542 to 855 with a larger file at 128K ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45), [others](#faster-on-a-gtx-1660-or-rtx-2060-what-others-found)). The server with 16 GB: **not measured**; its 28-32 and 343-366 tok/s were with 31 GiB | A file that fits: UD-IQ2_S and GSQ-RCO IQ3_XXS have 14.0 instead of 17.2 GB, about 17 to 25 % more experts on the card and 2 to 3 GB less RAM (calculated, [notes](research_notes/rustingstrata_three_cards/08-files-and-machine.md)); answers change a little. Or [one model on both PCs](#qwen4-as-one-model-on-two-pcs): each keeps only the experts of its own layers, about 5 GB on the server and 9 GB on the laptop instead of 14 GB on each (calculated, never run on two PCs). And: less RAM for chats put aside, nothing else running on that PC | `start rusting` gives chats put aside what the model leaves (`--cache-ram`) and says in a line `ram     :` when it is short (new). The window is in 4 bits below 24 GB. `download UD-IQ2_S` and `cluster --rusting` are there. A GSQ-RCO IQ3_XXS file has a download since 29 December: [`download abliterated`](#abliterated), SC117's abliterated one (15.5 GB); ISTA's own has none yet |
| 2 | **Reading new text.** A piece of a prompt needs most experts of every layer, and five in six are not on the card. They are copied to it for every piece, then the card computes | GTX 1660 with 31 GiB of RAM: 343-366 tok/s with RustingStrata 1.9.0 in pieces of 512 tokens, 154 with Strata ([measured](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)). RTX 2060 with 15.4 GiB and our patches: 218 in pieces of 512, after tuning 275, behind a long prompt 416 ([measured](#rtx-2060-measured), with swap in use). A GTX 1660 SUPER with 16 GB of RAM: about 550 in pieces of 2048 ([measured](https://github.com/nicoloproietti/qwen4-gtx1660), with a 2-bit file) | Bigger pieces mean fewer rounds of copying, and with 16 GB fewer rounds of reading from the SSD: 512 → 2048 should give a GTX 1660 about 420 to 470 tok/s if the RAM holds the model (calculated, [notes](research_notes/rustingstrata_three_cards/04-input-speed.md)). Long new prompts on a faster card: [the other PC](#the-gaming-pc-helps-while-nobody-plays); an RTX 3060 read about 1,000 tok/s at 128K ([measured by its owner](https://github.com/RustingStudio/RustingStrata/pull/400)) | Pieces of up to 2048 tokens (GTX 16) or 4096 are the default, through our patch 16, **never run on a GTX 1660**. `rusting tune` now also tries the engine's own fixed pieces of 1024 and 2048, and with less than 24 GB of RAM it starts from the bigger pieces, not from 512 |
| 3 | **Reading known text again:** after a restart, after another model, when the RAM had no room for the chat, or when the program changed its chat | 30,000 tokens take 1.5 to 3 minutes again (calculated from the speeds above). A day of a coding agent on the server (Strata, 31 GiB): 79 % of the time was reading, a third of that for chats that came back changed and a fifth for requests ended early ([measured](#gtx-1660-server-day)) | [`--shelf`](#chats-on-the-ssd): about a second from the SSD (calculated) | Off unless asked; compiled, never run. A full `rusting tune` now tries it at its end |
| 4 | **Writing: experts on the CPU.** Every token needs a few experts of each layer; those that are not on the card are computed by the CPU from RAM | On the GTX 1660 SUPER above: pieces of 2048 instead of 4096 leave more room on the card and wrote 53 instead of 47 tok/s; experts changing places four times as often +3 %; `--tail-skip 6` +8 %, where answers change. The engine built for every CPU with AVX2 wrote 22 % faster there than built for its own CPU (an i5-10400) | all of these | Tried by `rusting tune`; the second build after `bin/bun-engine rusting build --any-cpu` (new) |
| 5 | **Writing: the card itself** | One MTP draft: +7 to +16 % on a GTX 1660 SUPER, 0 to 9 % on gredo11dev's GTX 1660. On the RTX 2060, `mtp 1` wrote 40.2 against 35.4 tok/s for the tuned settings, in a 16K window ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)) | drafts | One draft is the default below 24 GB of video memory; `rusting tune` tries none, two, three and the other kinds |
| 6 | **Long chats.** The search of the window takes longer the longer the chat is | RTX 3060: reading 781 → 950 tok/s at 128K when only the chosen cells are loaded ([measured upstream](https://github.com/RustingStudio/RustingStrata/pull/377)). GTX 1660: not measured | `STRATA_CUDA_QSA_GATHER`, `STRATA_QSA_PAR=1` | Set by itself above 8 GB; `rusting tune` tries both behind 22,500 and behind 120,000 tokens. **Fixed on 29 December:** a setting tried behind the shorter prompt was skipped behind the longer one |
| 7 | **Several users.** A long prompt holds up everybody else | With 8 chats a short message waited 25.3 s behind a long prompt (RTX 2060, [#45](https://github.com/BenediktChlopik/bun-engine/issues/45)) | `STRATA_QUEUE=1` puts short messages first (patch 19); in that run it brought no gain | Tried at the end of `rusting tune` |
| 8 | **Tuning itself** | 105 starts in 4 hours 7 minutes on the RTX 2060: 2.4 minutes a start, because each loads the model again ([#34](https://github.com/BenediktChlopik/bun-engine/issues/34)). About 95 of them changed nothing | fewer starts, and a result before the end | [Changed on 29 December](#rustingstrata-the-third-engine): about 75 starts, the settings for one chat after 57, every gain written at once, `--minutes N` |

**Not a bottleneck:** the engine keeps its compiled kernels on the disk (`~/.cache/rusting_strata`), so a start does not compile them again. The pauses of 30 seconds while a prompt was read
([#43](https://github.com/BenediktChlopik/bun-engine/issues/43)) were the display, not the engine: a piece is reported when it is done.

**Looked at and left out:**

- Thinning out a prompt before it is read was 1.8 times as fast on a similar 35B model, but needs a helper model of about 3 GB, which does not fit beside Qwen4 on 6 GB. Fewer experts for the
  tokens of a prompt brought about 14 % in its paper.
- **JEPA.** It learns features of pictures and videos; here time goes into reading prompts and into experts. We found no way in which it brings tok/s ([report, German](<reports/JEPA Nutzen für bun engine.md>)). What it can
  do is in the [plan, item 0](#0-knowledge-handoff-jepa-embeddings--a2a-für-robotik--vla).
- Keeping the model loaded between the tries of `tune`: the engine reads its about 200 settings when it starts, and a process that holds a card cannot be copied.

**Still open, by what it could bring:**

1. The first run of [`cluster --rusting`](#qwen4-as-one-model-on-two-pcs) on the two PCs, with UD-IQ3_XXS or with the [abliterated GSQ-RCO IQ3_XXS](#abliterated) (15.5 GB, built on 29 December, never run). With 16 GB in
   both PCs this is the first thing to try. A download for ISTA's own GSQ-RCO IQ3_XXS, the same size without the changed weights, is still missing.
2. A fixed set of the most used experts in RAM where the file does not fit: PolyStrata wrote 8 to 48 % faster with it at a limit of 12 GB ([notes](research_notes/rustingstrata_three_cards/02-gtx1660-rtx2060.md)). And reading what is
   not in RAM past the file cache: +24 to +67 % reading in llama.cpp where the experts are 1.4 times the RAM or more, nothing at 1.13 times ([notes](research_notes/rustingstrata_three_cards/04-input-speed.md)).
3. A long new prompt read on the other PC's faster card, and its state sent over: about 0.4 GB for 30,000 tokens.
4. While the model writes, a very small predictor names the experts of the next layers, only so that the SSD starts reading them earlier. [Edge0](https://arxiv.org/abs/2609.18063) went from 1.8 to 3.3 tok/s on a MacBook with 16 GB, but there the
   guess replaces the model's own choice and changes the text; as a mere hint it would not. It helps only while the SSD is waited for: [WiSP](https://arxiv.org/abs/2606.21868) loaded experts ahead over PCIe on an RTX 3090 and got 38 to 60 % slower. Not built.

</details>

<details>
<summary><b>Estimates for one RTX 3060</b></summary>

On one RTX 3060 12 GB. All estimates, nothing measured, and none for the standard engine RustingStrata ([what is known about it](#pool-speed)). The Qwen4 figures assume enough RAM; with 16 GB expect less.

| Model | Chat tok/s | Code tok/s |
|---|---:|---:|
| **Qwen4-35B-A3B**, UD-IQ3_XXS, Strata, 256K window | **54-77** | **67-96** |
| **Muse Glimmer 30B**, llama.cpp (`--llama`), ternary hybrid, 16K window, no drafting | **22-23** | **22-23** |
| Muse Glimmer 30B, pure ternary, same | ~34 | ~34 |

Different file format and window: not a fair model comparison. Muse files (ternary by HCHs):

| File | Get it | Size | Answers |
|---|---|---:|---|
| **Hybrid** (default) | `download muse` | 11.7 GB | worse than 4-bit |
| Pure ternary | `download muse-ternary` | 8.8 GB | [much worse](docs/muse.md#the-model-files) |
| 3 bit, IQ3_XXS (one 12 GB card) | `download muse-iq3` | 11.1 GB | worse than 4-bit |

**One RTX 3060:** the 3-bit file fits the card whole. [0xVirlx measured](docs/muse.md#one-rtx-3060-alone) 21 tok/s with it, and 146-202 tok/s
when the model rewrites code (greedy; drafting from repeated text, on by default for one user). Not measured with our build.
By llama.cpp's memory estimate even [256K fits](docs/muse.md#one-rtx-3060-and-iq3_xxs-what-fits), if no other program uses the card.

[All speed tables](#speed-estimates-with-a-256k-window-toks) · [Muse details](docs/muse.md#expected-speed)

</details>

<a id="hardware-load"></a>
### Is the hardware always fully used?

**No.** For Qwen4 on RustingStrata with a GTX 1660 or RTX 2060 and 16 GB of RAM, analysed on 29 December: from the engine's source, a simulated plan of the video memory and gredo11dev's numbers.
**Nothing here ran on a card of ours.** What could be changed is changed (below); one limit stays. What makes it slow, part by part: [where the time goes](#bottlenecks).

| While | The card | The CPU (8 cores, 16 threads) |
|---|---|---|
| one chat writes | computes, then waits for the CPU, in each of the 40 layers | 8 threads compute the experts that are not on the card, then wait for the card |
| a prompt is read | computes or takes in experts the whole time (which of the two sets the pace is not measured) | **was almost idle:** it only copied experts to the card. Now it computes a part of them |
| nobody asks | idle | idle |

- **One chat cannot load the PC** (measured). A token passes 40 layers one after the other, and in each the card and the CPU take turns. On gredo11dev's RTX 2060 ([#45](#rtx-2060-measured)) one chat
  writes 36.0 tok/s and 8 chats at once 129.1 together: **one chat uses about 28 %** of what that PC writes with eight.
- **`nvidia-smi` and `htop` show about 100 % all the same** (read in the source, not measured). While the card waits for the CPU, its kernel asks for a flag in a loop, and the CPU threads do the same while
  they wait for the card. Waiting looks like work there. What tells more: the tok/s of one chat against several at once, which `rusting tune` measures at its end, the watts in `nvidia-smi`, and since 29 December the engine's own
  clock: it counts the seconds in which the CPU really computed experts ([patch 41](RUSTING_PATCHES.md), after `bin/bun-engine rusting build`), and `rusting load` prints them as "CPU work".
- **Video memory of a GTX 1660 at 256K** (simulated with the real model's shapes; 250 MB held by other programs, window in 4 bits in RAM): at most 5,321 of 5,894 MB are taken. At rest 574 MB are free: the
  512 MB that the engine keeps as a margin (`--vram-margin`) and 62 MB. On the card are 2,125 MB of weights that every token needs and 1,722 of the 10,496 experts (2,291 MB). `rusting tune` tries a
  margin of 256 MB, about 190 more experts; the start keeps 512, because a long prompt must not run out of memory.
- **CPU threads:** the engine computes with the 8 cores, not the 16 threads. Its author: the experts' work is bound by the speed of the RAM, so the second thread of a core does not help. `rusting tune` tries 16 and 7.
- **RAM and SSD:** full by design. The experts alone take about 14 GB, so with 16 GB of RAM a part of them comes from the SSD ([row 3 above](#bottlenecks)).
- **A second card in the same PC was idle:** `start qwen` took one card.

**Changed on 29 December** (in `scripts/rusting.py`, no new patch; checked without a card only):

| What idled | Now | The old way |
|---|---|---|
| the CPU while a prompt is read | it computes a part of the experts that are not on the card (the engine's own `--prefill-cpu`). The engine moves that part layer by layer until CPU and card need the same time, so neither waits for long | `--no-prefill-cpu` |
| a second free card (4 GB or more, below 24 GB, less than 1 GB in use) | [joins by itself](#rusting-two-cards), for one chat: one model on both, 5,618 instead of 1,706 experts in video memory (simulated) | `--gpu N` |

- **Answers can differ a little with the CPU's help,** also between two runs: the CPU rounds an expert differently from the card (it does so for every token that is written, too), and how many it takes
  follows the clock. `rusting check` therefore compares without it.
- **Measured once, on gredo11dev's RTX 2060** ([#48](https://github.com/BenediktChlopik/bun-engine/issues/48), [single tries](#rtx-2060-measured); one start each, with swap in use, before it was the start's setting): with the CPU's help a prompt of 22,500 tokens was read at
  488 instead of 416 tok/s, and the answer behind it written as fast (31.1 against 30.8). The short figures of that start were lower (reading 212 against 275, writing 29.4 against 36.0), which can be that laptop's jumps.
  A margin of 256 MB wrote 29.7 against 35.7 tok/s in its one start, so the start keeps 512.
- **`rusting tune` measures both** and keeps what is faster: prompts without the CPU, and each card alone against both. How much either brings on a GTX 1660 is not known. The engine's own benchmark commands use `--prefill-cpu`,
  there with the whole model in RAM (`--arena`), which 16 GB do not allow: here the CPU reads its experts from the file cache or the SSD, as it does while writing.
- On the simulated card (a tiny model with random weights) a short chat of two turns with the start's settings wrote the same tokens with and without the CPU's help, once with all experts on
  the card and once with 15 % of them. On two simulated cards with every expert on the CPU the same chat wrote these tokens too, with the CPU's help. That shows that it runs with our
  switches, not how fast it is.

**See it on your PC** (a minute or two, changes nothing; tried with a stand-in server only):

```bash
bin/bun-engine start qwen && bin/bun-engine rusting load      # reads a new prompt of 4,000 tokens, writes 200: card (watts, memory), CPU, SSD, experts on the card, and "CPU work": the share of the time the CPU really computed
bin/bun-engine stop && bin/bun-engine start qwen --users 4 && bin/bun-engine rusting load   # also four chats at once: one chat's share of what the PC can write
```

**What stays:** while it writes, one chat alone uses under a third of what the PC can do (on that RTX 2060). Ways to use the rest: several chats at once ([`start qwen --users 4`](#rtx-2060-measured)), one model on each card
(`pool mode per-card`), and the MTP draft that is on anyway (40.2 against 35.9 tok/s on that RTX 2060, at a 16K window).

## 📏 Benchmarks

<details>
<summary><b>Every measured result</b></summary>

State: 29 December 2026. This section collects the measured results found in this repository, its branches, its issues and the Bantam submodule.
Estimates and simulations are left out.

**This project itself has not measured any model on a graphics card or on the target PC.** The GPU numbers below come from a user or from the
projects this one builds on. Setups differ in card, model file, RAM and prompt, so do not compare rows across sections.

| Section | Who measured | Hardware | Checked by us |
|---|---|---|---|
| [1](#1-user-reports-gredo11dev) | gredo11dev (a user of this repository) | GTX 1660; RTX 3060 | no |
| [2](#2-tritfabric-fpga-board-and-i7-5820k) | TritFabric, the project the board engine comes from | i7-5820K, with and without one FPGA 1768 | no |
| [3](#3-this-fork-cpu-only) | this fork | cloud CPU, no card | own runs |
| [4](#4-bantam-gtx-1660-super) | Bantam's author | GTX 1660 SUPER | no |
| [5](#5-other-reports) | others | various | no |

"Decode" is writing the answer, "prefill" is reading the prompt, both in tokens per second (tok/s).

### 1. User reports (gredo11dev)

#### 1.1 Qwen4-35B-A3B on a GTX 1660, 27 and 28 December

Unraid, Ryzen 5 2600, 31 GiB RAM + 15 GiB swap, GTX 1660 6 GB, SATA SSD, 256K window. Sources: issues
[#23](https://github.com/BenediktChlopik/bun-engine/issues/23), [#24](https://github.com/BenediktChlopik/bun-engine/issues/24),
[#25](https://github.com/BenediktChlopik/bun-engine/issues/25), [#30](https://github.com/BenediktChlopik/bun-engine/issues/30), [#31](https://github.com/BenediktChlopik/bun-engine/issues/31), [#39](https://github.com/BenediktChlopik/bun-engine/issues/39) and gredo11dev's files in [`bench/`](benchmarks/gtx1660-strata/qwen4-slow-gtx1660.md) (results, log, `run.sh`).

| Engine and model file | MTP | Decode | Prefill, cold | First token, warm | RAM | VRAM |
|---|---|---:|---:|---:|---:|---:|
| RustingStrata 1.9.0, UD-IQ3_XXS GGUF | on | 30-32 | 343-366 | 0.10-0.16 s | 7.7 Gi | 5.4 Gi |
| the same | off | 28-32 | 343-366 | 0.14-0.17 s | 7.7 Gi | 5.4 Gi |
| Strata 0.2.44, `Balanced.strata` (22.64 GB) | on | 16.0-18.1 | 124.4 | 0.25 s | 25 Gi | 5.3 Gi |
| the same | off | 16.0-18.1 | 124.0 | | 25 Gi | 5.3 Gi |
| Strata 0.2.44, `Compact.strata` (11.49 GB) | on | 21.1-26.6 | 134.9 | 0.17 s | 19 Gi | 5.3 Gi |
| the same | off | 23.6-25.7 | 134.9 | | 19 Gi | 5.3 Gi |
| Strata through `strata.py`, UD-IQ3_XXS GGUF | on / off | about 32-34 | about 137 | 0.10 s | 22 Gi | 5174 MiB |

Single runs through [`benchmarks/gtx1660-strata/run.sh`](benchmarks/gtx1660-strata/qwen4-slow-gtx1660.md), 256 generated tokens after a warm-up:

| Profile | Series | Run 1 | Run 2 |
|---|---|---:|---:|
| balanced, MTP on | 1 | 16.24 | 17.40 |
| compact, MTP on | 1 | 21.13 | 25.28 |
| compact, MTP on | 2 | 21.42 | 25.05 |

RustingStrata by prompt length:

| Prompt | Decode | Prefill, cold |
|---|---:|---:|
| short | about 31 | |
| 5.6K tokens | 32.0 (MTP on), 29.4 (off) | about 343-365 |
| 22.5K tokens | 32.1 | 366 (22,493 tokens in 61.5 s) |

Read with care:

- The window was 256K, but the longest prompt in these tables had 22.5K tokens. Later chats reached 168K (below). A full 256K run is still open.
- On 28 December the reporter wrote that it is not known whether RustingStrata's 343-366 tok/s were reached with a cache that already held the prompt ([#39](https://github.com/BenediktChlopik/bun-engine/issues/39)).
- All RAM figures except RustingStrata's are above the 16 GB that this project allows. Nothing was run with 16 GB.
- RustingStrata needed `--kv q8 --kv-host all --chunk 512` to start at 256K (#24). `rusting run` sets what it needs by itself now ([settings](#rustingstrata-the-third-engine)).
- #25 says in words that Strata's prefill is faster and uses less RAM than RustingStrata's. Its own numbers say the opposite; the table follows the numbers.
- The measuring script (`bench_strata.py`) is not in the repository.

What the reporter concluded (#23):

- Their goal was more than 15 tok/s at 256K; every setup in the table reached it. Their llama.cpp server before wrote about 17 tok/s.
- MTP drafts gave Strata Balanced 1.5-2 tok/s more, Compact about 1, RustingStrata next to nothing.
- Strata's warning that Balanced "may run slower" on a 6 GB card was too gloomy for them: 18.1 tok/s.
- They chose RustingStrata 1.9.0 with UD-IQ3_XXS for daily use, because it read prompts fastest and needed the least RAM.
- Only speed was measured. How good the answers of `Balanced.strata` and UD-IQ3_XXS are was not compared.
- By their estimate, reading a full 256K prompt would take about 35 minutes with either engine.
- The server started by the wrapper listened on 127.0.0.1 only; for another PC on the network they had to start the engine themselves with
  `--addr`. `strata run` takes the address from `Q4_HOST`.

**Strata, our build, on the same PC** ([#30](https://github.com/BenediktChlopik/bun-engine/issues/30), [#31](https://github.com/BenediktChlopik/bun-engine/issues/31), [#39](https://github.com/BenediktChlopik/bun-engine/issues/39); driver 615.78.08, nvcc 12.4, commit `2e38473` with
pull request 29, `--main 0 --helpers none`).

The server with the tuned settings (`--own --kv-resident 8192 --draft mtp:2`), from the engine's log, 28 December:

| Prompt | of it known already | reads, tok/s | writes, tok/s |
|---|---:|---:|---:|
| **16,023 tokens, new** | 0 | **153.7** | 28.3 |
| 168,317 tokens | 165,487 | 309.8 | 33.1 |
| 165,491 tokens | 160,573 | 324.9 | |
| 159,039 tokens | 158,314 | 258.1 | |

Writing stayed at 33.1-34.5 tok/s, also in chats of more than 160,000 tokens.

What `strata tune --own` found on the way there. "Reads" is its own prompt of a few thousand tokens:

| Setting | writes | reads |
|---|---:|---:|
| ready-made engine, as set up (the best of its 14 rows) | 32.1 | 133 |
| our build, as set up, first start of the day | 22.1 | 134 |
| drafts: up to 2 tokens / 4 tokens | 25.5 / 23.8 | 144 / 152 |
| drafts: smaller draft layer / word table in 4 bits | 23.7 / 23.4 | 152 / 146 |
| **experts: decoded in one go** | 28.4 | 152 |
| experts: inputs in shared memory / gate and up in one kernel | 25.3 / 24.1 | 151 / 136 |
| layers independent / fewer launches | 16.9 / 21.1 | 143 / 144 |
| tables: inputs loaded once / unrolled loops | 16.7 / 20.4 | 145 / 144 |
| attention: two cells per step / queries in registers | 22.3 / 28.3 | 141 / 138 |
| GPU priorities in the graph | 28.0 | 144 |
| **cache: new experts one step later** | 31.7 | 153 |
| DraftBridge | 31.8 | 153 |
| CPU: 3-bit rows with AVX2 / likely experts read ahead | 30.8 / 21.5 | 150 / 142 |
| GTX 16: without the newer Turing kernels / draft checks unrolled | 30.8 / 31.4 | 137 / 153 |
| GTX 16: window search (`SELECT_SIMT=1`) | 32.0 | 152 |
| GTX 16: attention without tensor-core instructions, FP32 / fp16 | 28.9 / 30.2 | 153 / 152 |

How many tokens of the window stay on the card, also behind a prompt of 70,000 tokens:

| Tokens on the card | writes | reads the short prompt | writes behind 70K tokens |
|---:|---:|---:|---:|
| 131,072 | does not fit | | |
| 65,536 | 29.5 | 137 | 26.9 |
| 32,768 (our default until 27 December) | 31.8 | 153 | 29.2 |
| 16,384 | 23.5 | 218 | 24.2 |
| **8,192 (now the default on 8 GB or less)** | **33.4** | 368 | **32.4** |
| 4,096 | 32.6 | 358 | 20.1 |
| 8,192, window in 4 bits (`--kv q4_0`) | 29.9 | 367 | 29.8 |

- **30 tok/s writing is reached. 300 tok/s reading is not:** new long prompts are read at about 150 tok/s. This page said otherwise on 27 December; that rested on
  the 368 in the last table.
- **Why 368 there and 154 with a real prompt?** The reporter takes the 368 for a prompt that was cached. Our reading of the numbers is another one, **a guess, not tested:** `tune` starts
  the server anew for each row, and the figure follows the setting (368, 358 and 367 with 8,192 tokens or fewer on the card, 137 to 218 with more). The short prompt fits into the part of the window
  that is on the card, 16,000 tokens do not. Either way it says nothing about long prompts. `tune` now also shows how fast the long prompt itself is read.
- Settings that should be equal lie between 17 and 32 tok/s, with 6.3 GiB of swap in use and the disk 97 % full at the time. So single rows say little; `tune` now
  measures gains twice.
- **Came on 29 December** ([#48](https://github.com/BenediktChlopik/bun-engine/issues/48), [1.1c](#gtx-1660-server-day)): a prompt of 206,523 tokens with MTP on and off, twelve turns behind it with RAM and video memory, and the server's log of a whole day.
  **Still to come from the reporter:** llama.cpp with our patches on this PC, and a run over hours.

**One change at a time.** To find out what a setting does, with a new prompt of 22.5K tokens, as in the RustingStrata figures. Each line takes one start and writes
`runs/measure/NAME/qwen.md`. `measure` starts with the tuned settings if there are any, so put them away first:

```bash
mv runs/strata/start-tuned.sh runs/strata/start-tuned.away     # rename it back afterwards
m() { MEASURE_DIR=runs/measure/$1 bin/bun-engine measure qwen --only =strata --fill 22500 -- --main 0 --helpers none "${@:2}"; }
m base                        # 8192 tokens on the card
m base-again                  # the difference to the line above is the noise: smaller steps mean nothing
m window-32k --kv-resident 32768
m window-4k --kv-resident 4096
m piece-8k --prefill 8192     # tokens read at once; may not fit 6 GB
m piece-2k --prefill 2048
m kv-4bit --kv q4_0           # half the size; answers change a little
m own --own                   # after "strata build"
MEASURE_DIR=runs/measure/rusting bin/bun-engine measure rusting --ctx 262144 --only =plain --fill 22500
```

<a id="rtx-2060-measured"></a>
#### 1.1b Qwen4-35B-A3B on an RTX 2060, 28 December

From gredo11dev's laptop ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)): RTX 2060 6 GB, Debian, 15.4 GB RAM, UD-IQ3_XXS, RustingStrata 1.9.1 with our patches as of `2fcb32f` (01 to 24), CUDA 13.1.
**The first numbers of our patched RustingStrata on a real card.** `tune` with a 256K window: 105 tries, 4 hours 7 minutes.

| | writes | reads |
|---|---:|---:|
| as set up | 34.3 | 218 |
| **tuned** | **36.0** | **275** |
| tuned, behind a long prompt | 30.8 | 416 (the long prompt itself) |
| 8 chats at once, together | 129.1 | a short message waits 25.3 s behind a long prompt |

- **The goal of 30 tok/s writing and 300 reading is reached** by the figures behind a long prompt. `rusting check`: 3 of 3 answers unchanged.
- **Patches:** 02, 12, 14 and 16 stay on; 20 and 21 were slower elsewhere; 01, 03 to 11, 15, 19 and 22 to 24 brought no gain. The same setting twice differed by 6.3 to 8.3 %, with
  3.9 to 4.9 GiB of swap in use, so smaller gains could not be seen. That is no proof that a patch does nothing, nor that one that stayed on helps.
- Patches 25 to 34 came later and are not measured.

The report of `bench rusting --report` for the same laptop, tok/s:

| `--mtp 1` | fast, bridge | fast | 4 drafts, SpecFit | plain | tuned | 4 drafts | context drafts | window in 4 bits |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **40.2** | 38.0 | 37.3 | 37.2 | 35.9 | 35.4 | 35.3 | 31.3 | 28.2 |

**Why one draft beats the tuned settings here:** probably because the two did not measure the same window. Without `--ctx` this report used 16,384 tokens, which stay on the card, while `tune` had
searched the best for 256K with the window in RAM. Changed on 29 December: the report now takes the window that was tuned and names it, and says so when another setting is clearly ahead;
`rusting run` starts an RTX 2060 with one draft by itself; `tune` tries drafts once more at the end, measures the start and the best again one after the other, and warns when the
noise is above 5 %. The changed `tune` has not been run yet. Compare on the laptop, with the swap emptied before:

```bash
sudo swapoff -a && sudo swapon -a                # needs enough free RAM
bin/bun-engine measure rusting --only tuned      # the window that was tuned
bin/bun-engine measure rusting --only "mtp 1"
```

**Single tries of that run** (`laptop/rusting-tune.log` in the raw logs of [#48](https://github.com/BenediktChlopik/bun-engine/issues/48)). Each is one start. The same setting twice differed by 6 to 8 %, and the short prompt
was read at 151 to 384 tok/s whatever was set, so take them as hints:

| Try | writes | reads | reads the long prompt | writes behind it |
|---|---:|---:|---:|---:|
| the best that was kept | 36.0 | 275 | 416 | 30.8 |
| two drafts / as many as pay off (SpecFit) | 41.4 / 43.0 | 221 / 248 | | |
| pieces of 512 tokens, in a buffer of their own (patches 03, 10) | 34.7 | 209 | 278 | 29.9 |
| pieces of up to 4,096 tokens (the best: up to 1,024) | 29.0 | 297 | **605** | 27.9 |
| layer by layer, 4,096 tokens at once (patch 20) | 36.3 | 355 | **531** | 29.3 |
| layer by layer, 8,192 / 16,384 tokens | 35.9 / 34.0 | 384 / 384 | 528 / 546 | 23.7 / 24.9 |
| some experts on the CPU (`--prefill-cpu`) | 29.4 | 212 | 488 | 31.1 |
| the window in 4 bits (`--kv q4`) | 33.1 | 228 | 425 | 32.5 |
| 256 instead of 512 MB of the card kept free | 29.7 | 307 | | |
| without the window that takes its RAM bit by bit (patch 14) | 30.0 | 156 | | |
| prompts on int8 tensor cores (patch 06) / with integers, without tensor cores | 33.7 / 34.4 | 291 / 151 | | |
| the model file in huge pages | **8.5** | **40** | | |
| kernel blocks of 128 | does not compile | | | |
| changes the answers: LuckySpec / experts on the card preferred | 48.3 / 41.5 | 201 / 287 | | |

- **The long prompt's figure is the steady one:** fourteen starts whose settings have nothing to do with the pieces read its 22,500 tokens at 410 to 427 tok/s. Three kinds of settings moved it up: bigger pieces, layer by layer, and the CPU's help.
- **None of the three was kept.** Patch 20 with 4,096 tokens lost 5 % of the writing behind the long prompt, which is less than two equal runs differ by on this laptop; a fixed limit of 3 % ended it. Bigger pieces and
  the CPU's help wrote 18 to 19 % slower in the short test of their start, which may be real or that laptop's jumps. Counted over a turn with that prompt and an answer of 500 tokens, patch 20 would have taken 59 instead of
  70 s, the CPU's help 62.
- **Two drafts and SpecFit wrote 41 to 43 tok/s** and were not kept either: in their start the short prompt was read more slowly, which another number of drafts should not change.
- **Changed on 29 December:** `rusting tune` counts a gain, and a loss elsewhere, only beyond what two runs of one setting differ by, for each figure. A try that gains is measured twice before a loss counts against it, and another
  way to draft is judged by writing. Below 24 GB of RAM it does not try the model file in huge pages any more, and nowhere the kernel blocks of 128. Checked with stand-ins: what the laptop keeps now, only a new run tells.
- **As a running server** with the tuned settings: a new prompt of 16,355 tokens was read at 447 tok/s, the first word came after 37 s, then 27.1 tok/s. The next turn read 2,782 new tokens at 349 tok/s (16,611 known): first word
  after 8 s, then 31.5 tok/s. A second question about the same long text took 21.6 s, and 3.9 s with patch 21, which was not kept because that start wrote 26.9 tok/s.
- `bench` on the same laptop, medians of three: prose 36.2, code 34.0, edits 35.5, German 39.9 tok/s. Building the engine took 4 min 48 s there and 6 min 24 s on the server.

<a id="gtx-1660-server-day"></a>
#### 1.1c A day of a coding agent in the server's log: GTX 1660, 28 December

From gredo11dev's raw logs ([#48](https://github.com/BenediktChlopik/bun-engine/issues/48), branch [`logs/rawdata-20261229`](https://github.com/BenediktChlopik/bun-engine/tree/logs/rawdata-20261229), `tower/run.log`):
the server of 1.1 while a coding agent worked with it. GTX 1660, **31 GiB of RAM**, Strata (our build), 256K window with 8,192 tokens of it on the card. 242 requests between 28 December 01:31 and
29 December 02:41, 4.8 hours of work in all. Counted with [`bin/bun-engine logs --day`](benchmarks/server_day.py), which does the same for your log.
**Not measured: 16 GB of RAM, and RustingStrata,** the standard engine now.

**Four fifths of the waiting was reading prompts, one fifth writing.**

| | |
|---|---|
| reading prompts | 79 % of the time, 3.8 hours |
| writing answers | 21 %, 1.0 hour, 126,795 tokens |
| prompt tokens sent | 21.2 million, 88.4 % of them known already |
| read | 2.04 million tokens |
| reads of 20 seconds and more | 48 requests: 96 % of the reading, 76 % of all the time |

Writing did not depend on the chat's length (answers of 200 tokens and more, median): 33.3 tok/s below 32K tokens, 34.5 up to 131K, 33.5 up to 200K, 31.4 above.

**How fast a prompt was read depended on how much of it was new** (reads that were not ended early):

| New tokens | Requests | Read at, median | The middle half |
|---|---:|---:|---|
| 1 to 127 | 36 | 83 tok/s | 67 to 95 |
| 128 to 511 | 88 | 170 | 148 to 201 |
| 512 to 1,023 | 36 | 239 | 222 to 260 |
| 1,024 to 5,631 | 33 | **303** | 283 to 327 |
| **5,632 and more** | 38 | **146** | 145 to 147 |

- **The step is at two pieces.** The engine read in pieces of 2,816 tokens, and all 38 reads of two pieces or more lay between 127 and 154 tok/s, the 33 below at 193 to 340. Strata's source names what changes there: on one card
  with few experts in video memory it reads a prompt of two pieces or more layer by layer (`small_card_prompt_path` in `engine/include/strata/core/sm120_series.hpp`). Its authors measured that as 9 to 50 % sooner
  on an RTX PRO 5000 and an RTX 5070; for RTX 30 cards with 8 GB the same source notes a loss of 23 to 38 % at 16K tokens and keeps the old way there (comments in `engine/src/program/generate.cpp`).
  The log fits: while a long prompt is read, two pieces are reported together every 36 to 38 seconds.
- **Changed on 29 December:** `strata run` lets a GTX 16 go on piece by piece (`STRATA_PREFILL_LAYER_MAJOR=0`; Strata's own way: `--set STRATA_PREFILL_LAYER_MAJOR=1`). **The switch itself has never run on a card.** If long
  prompts are then read as the shorter ones were, the reads of two pieces and more take half the time; they were 75 % of all the time here. Both ways round differently, as they do today between a short prompt and a long one.
  One start each tells it: [plan 1](#1-more-toks-on-the-gtx-1660).
- This is the likely reason for the 153 against 368 tok/s of [#31](https://github.com/BenediktChlopik/bun-engine/issues/31): the tuner's prompt was shorter than two pieces, real prompts are not.
  A guess for the slower rows of that table: with more of the window on the card the pieces get smaller, so the same prompt has two of them.

**What was read at length, and why:**

| Why | Reads | Time | Of the reading |
|---|---:|---:|---:|
| a chat came back with only its first 16,896 tokens known (11), and the tries after it (4) | 15 | 78 min | 34 % |
| a test: one prompt of 206,523 tokens, three times from the start | 3 | 68 min | 30 % |
| nothing known: a new chat, a restart, or a chat that the engine no longer had | 9 | 47 min | 21 % |
| the same test: another question behind the same text | 12 | 13 min | 6 % |
| other reads with a part known | 9 | 12 min | 5 % |

- **Eleven times back to 16,896 tokens.** A chat of 41,000 to 130,000 tokens had more than 99 % of its prompt known in the turn before. Then only its first 16,896 tokens were, and 17,000 to 95,000 tokens were read again,
  2 to 11 minutes each time. In nine of the eleven the new prompt was 600 to 7,000 tokens shorter than the one before: the program had cut or replaced something inside its chat. Strata keeps six points to go on from,
  the first one and the five used last. Those five lie at the last turns, so a change further back leaves only the first.
  **The likely cause:** all eleven came after a restart with the chat setting `preserve_thinking=False` (line 1,363 of the log), none before it. A new message of the user then takes out the thinking of the turn before.
  The log does not say who wrote each request, so this is not proven ([what helps](#dropped-thinking)).
- **Eleven requests were ended early** by their program while the prompt was read: 44 minutes, a fifth of the reading, and 362,879 tokens read for requests that got no answer. Eight ended after 6 to 162 seconds, three after 483, 597 and
  889 seconds. The next try went on from the last point the engine had kept; 81,820 tokens were lost when two other requests came between, and 11,260 because the first point comes after 16,896.
- **The test with 206,523 tokens** (79 % of the window, the longest prompt so far): 22.7 minutes to read from the start (151.8 tok/s), then 29.0 tok/s. Another question behind the same text read 9,414 tokens again each
  time, 64.5 s, because the last point lay at 197,120 tokens. Behind it: 31.2 to 32.9 tok/s with MTP drafts, 23.6 to 33.2 without, so drafts made no clear difference there. Six turns each, steady: 5,454 MiB of video memory
  and 24.5 to 25.3 GiB of RAM with drafts, 5,446 MiB and 23.0 to 23.5 GiB without. After each restart the 13.2 GiB of experts loaded in 55 to 78 s.
- **Experts:** 1,016 of them (1.32 GiB) were on the card. For a token, 69 % of the experts it needed were there (median), 18 % came over PCIe and 13 % were computed by the CPU. Answers were not faster where more were on the card.

**Changed on 29 December for the first and fourth row,** in `strata run`, with Strata's own options and in the same RAM; none of it has run on a card (`--chat-cache plain` leaves them out):

| Option | What it does |
|---|---|
| `--prompt-cache-spread` | the six points lie spread back from the end of a chat. A change some thousand tokens back then reads about that much again, not the whole chat (Strata's `docs/DETAILS.md`: 10.2 against 40.0 s in a chat of 82,593 tokens) |
| `--prompt-cache-tail` | one more point near the end of a long prompt, on one card. Another question behind the same text then reads about one piece again |
| `--conversation-cache-min-tokens 2048` | short requests that a program sends by itself (titles, summaries; six of 29 to 407 tokens here) take none of the four places for parked chats |

**What a program can do itself:** leave the start of its chat as it is, shorten old turns seldom and then much at once, and wait longer for an answer than a long read takes. At 150 tok/s a full window reads for 29 minutes.

#### 1.2 Muse Glimmer 30B on an RTX 3060, 25 December

Ryzen 7 5800X, 24 GB RAM, RTX 3060 12 GB, NixOS 25.05; `Muse-Glimmer-1.5-30B-IQ3_XXS.gguf`, 256K window, 164-token prompt, 120 generated
tokens, n-gram drafting on. Source: issue [#5](https://github.com/BenediktChlopik/bun-engine/issues/5). Measured with the code of that day;
the planner has changed since and this has not been repeated.

| Setup | Decode | FFN layers on the CPU | Prompt |
|---|---:|---:|---:|
| this fork, `--kv f16` | 0.53 | 35 | 388 ms/token |
| this fork, `--kv q4_0` | 1.31 | 19 | 76 ms/token |
| hand-set llama.cpp | about 2 | 10 and the input embedding | |

### 2. TritFabric: FPGA board and i7-5820K

Measured by the upstream project [TritFabric](https://github.com/flufy3d/TritFabric) from 5 to 12 December: i7-5820K (6 cores, 12 threads),
32 GB DDR4-2133, Windows 10, one Microsoft FPGA 1768 (Arria 10) at 175 MHz. Model: AitherZeal-35B-v2 ternary, 23.55 GB. The engine has been
renamed and ported to Linux since; the raw logs are not in the repository. Full reports in [`reports/`](reports/).

#### 2.1 Where it ended up (12 December)

| Decode, 12 threads | 64K | 128K |
|---|---:|---:|
| CPU alone | 15.30 | 15.01 |
| CPU + 1 board | 20.87 | 20.44 |
| CPU + 1 board, 4 guesses per step, repetitive text | 30.35 | |

| Cold prefill in minutes, 12 threads | 32K | 64K | 128K |
|---|---:|---:|---:|
| llama.cpp baseline | 35.5 | | |
| CPU alone | 9.05 | 19.7 (older code) | |
| CPU + 1 board | 5.49 | 11.29 | 23.15 |

The llama.cpp baseline decoded 5.0 tok/s at 32K.

#### 2.2 llama.cpp baseline, CPU alone ([M2](reports/m2-qwen4-port-assessment.md))

| Prompt | Prefill | Decode |
|---|---:|---:|
| 2,048, cold | 16.5 | 6.3 |
| 2,048, warm | 14.4-19.5 | 8.0 |
| 4K | 18.0 | 6.1 |
| 8K | 17.6 | 6.4 |
| 32K | 15.3 | 5.0 |

Peak memory at 32K: 8.99 GB. Decode by threads at 2,048: 6 threads 8.0, 8 threads 7.2-8.0, 10 threads 7.7, 12 threads 5.9.

#### 2.3 Own CPU engine against llama.cpp ([M2b](reports/m2b-32k-quality-g2b.md), medians of 3, 6 decode threads)

| Prompt tokens | llama.cpp prefill / decode | TritFabric prefill / decode |
|---|---:|---:|
| 18 | 14.54 / 8.13 | 20.95 / 14.14 |
| 6,370 | 18.39 / 7.11 | 56.14 / 14.04 |
| 14,829 | 17.77 / 7.31 | 55.55 / 13.94 |
| about 32.5K | 15.3 / 5.0 (one run) | 44.28 / 11.07 |

At 64K: prefill 54.75 (one run), decode 12.93. Quality at 32K: RULER 7 of 7, NoLiMa 3 of 3, multi-hop 0 of 1 (both engines fail it the same
way).

#### 2.4 CPU engine, later state ([M3](reports/m3-host-engine-g3.md), [M3 FOR-32](reports/m3-host-for32-fastmath-5820k.md))

- 64K decode, 12 threads: 14.42; 6 threads: 12.93. Over the milestone: 11.42, 12.65, 14.36, 14.40, 14.42.
- 64K prompt (64,584 tokens): 1,179.7 s, 54.75 tok/s. Peak memory 8.04 GiB. Snapshot 879.9 MB, saved in 4.56 s, loaded in about 0.46 s.
- Drafts from repeated text (3 tokens, 6 threads): 18.64 against 11.37 without; code prompt 12.53 to 16.44; 4K context 12.35 to 11.93.
- With FOR-32 weights, 64K decode: 14.23 without, 15.30 with. Prefill of 2,048 tokens: 58.59 exact, 61.33 with fast-math (12 threads); 41.79 and
  44.68 (6 threads).

#### 2.5 The board alone ([M4 pre-check](reports/m4-wp20-hardware-precheck.md), [M4 gate](reports/m4-gate-g4-onboard.md))

| What | Result |
|---|---|
| PCIe, 64 MiB to the board / back | 7.105 / 7.065 GB/s; both at once 13.031 |
| Board DDR4, sequential read / write | 36.50 / 36.34 GB/s |
| DDR4 read by the compute core (4 test cases) | 33.57-36.47 GB/s |
| 4 KiB to the board | 3.98 µs |
| Empty command | 2.70 µs |
| Correctness | 78 of 78 test vectors, 3 rounds, no difference |
| Die temperature | 50.4-51.7 °C |

#### 2.6 CPU and board together ([M5 live](reports/m5-live-heterogeneous.md), [M6](reports/m6-128k-and-hardening.md))

64K decode, one answer at a time:

| Work split | 12 threads | 6 threads |
|---|---:|---:|
| CPU alone | 15.37 | 12.63 |
| fixed 50/50 | 12.27 | 11.64 |
| rebalanced | 20.85 | 17.65 |

| Guesses checked 4 at a time | Without | With | Accepted |
|---|---:|---:|---:|
| 64K prompt | 19.47 | 30.35 | 100 % |
| code | 20.81 | 26.95 | 81.2 % |
| frequently used code | 20.00 | 19.56 | |
| 4K context | 19.93 | 18.74 | |

Decode by context length with the board: 64K 20.81, 80K 20.69, 96K 20.60, 112K 20.53, 128K 20.41. Highest die temperature 68.0 °C.

#### 2.7 Cold prefill ([M5 prefill](reports/m5-prefill-adr0007-g5.md), [WP-3.3](reports/m5-wp33-prefill-opt.md), [M6](reports/m6-128k-and-hardening.md))

| Run | Window | With board, exact | With board, fast-math | CPU alone |
|---|---|---:|---:|---:|
| first version (WP-3.2) | 32K | 432.4 s (75.04 tok/s) | 406.3 s (79.86) | 590.8 s (54.93) |
| first version (WP-3.2) | 64K | 864.2 s (74.73) | | |
| faster version (WP-3.3) | 32K | 329.4 s (98.52) | 310.4 s (104.53) | 542.9 s |
| faster version (WP-3.3) | 64K | 677.3 s (95.36) | | |
| M6 | 128K | 1,388.8 s (92.21) | 1,288.4 s (99.40) | |

128K snapshot: 1,678.7 MB, saved in 11.25 s, restored in 0.78 s, identical answers. Quality at 128K: 5 of 6.

#### 2.8 Server through the HTTP API ([docs/server.md](docs/server.md#performance-and-tuning), single runs)

| What | Result |
|---|---|
| Decode, warm, 6 / 12 threads, high priority | 20.7-21.0 / 21.0-23.1 |
| Decode, 6 / 12 threads, normal priority, other programs running | 17.7-19.0 / 4.9-5.6 |
| New text, 10,411 tokens of context, model on SSD | prefill 93.5, decode 16.4 (repeated: 17.9) |
| The same kind of request, model on HDD | prefill 22.7, decode 6.47 |
| Cold prefill, 10,468 tokens, 12 / 6 prefill threads | 94.7 / 37.9 |
| New agent session, prompt start from the disk cache | 87 ms |
| Memory at a 64K window | 11.6 GiB working set, 3.3 GiB private |

#### 2.9 Pictures ([M7](reports/m7-image-input.md), 12 threads)

| Picture | Vision tower, Q8_0 / F16 | Reading it | First answer | Decode after it |
|---|---:|---:|---:|---:|
| 640×384, 240 tokens | 2,515 / 2,832 ms | 3.24 s for 289 tokens | 6.0 s | 20.20 |
| 1280×800, 1,000 tokens | 14,238 / 15,870 ms | 10.80 s for 1,056 tokens | 25.1 s | 17.78 |

#### 2.10 Quality of the ternary model ([report](reports/quality-benchmarks.md))

Against Qwen4-35B-A3B Q4_K_M, which ran on a Google Colab L4 with llama.cpp. Score in percent:

| Test (items) | Ternary | Q4_K_M |
|---|---:|---:|
| BFCL, tool calls (280) | 80.0 | 85.4 |
| HumanEval+, code (164) | 54.9 | 88.4 |
| IFEval, instructions (120) | 66.7 | 83.3 |
| GSM8K, maths (100) | 88.0 | 98.0 |
| MMLU-Pro, knowledge (112) | 60.7 | 91.1 |

Answers stuck in a loop: ternary 30 of 776, Q4_K_M none. Engine comparison on 100 paired questions: TritFabric 69 right, llama.cpp 64 (no
clear difference).

### 3. This fork, CPU only

Run in cloud workspaces with a few CPU cores, no card and no board. They show the effect of single changes, not the speed of your PC.

**Linux port** ([docs/linux.md](docs/linux.md#what-changed), 2 cores of a cloud Xeon):

| Change | Before | After |
|---|---:|---:|
| Model weights in 2 MB memory pages | 128.6 ms/token | 125.7 ms/token |
| Reading table rows that are not in RAM | 1.36 ms/token | 0.16 ms/token |
| Data read from disk for 200 tokens | 371 MB | 12 MB |

**The CPU's own work beside the boards** ([docs/bantam.md](docs/bantam.md#the-hosts-part-of-the-time), `bench_board_host`: boards replaced by
stubs that answer at once; ms per token, 2 cores, 2.1 GHz):

| Setup, share of rows on the CPU | Before | Now | Now, threads awake |
|---|---:|---:|---:|
| UD-IQ3, 1 board, 73 % | 52 | 25-26 | 21-24 |
| UD-IQ3, 2 boards, 47 % | 36 | 17 | 14-15 |
| UD-IQ3, 3 boards, 20 % | 18.6 | 10 | 7-7.5 |
| UD-IQ3, 4 boards, 0 % | 1.5 | 1.1 | 1.1-1.4 |
| Muse, 2 boards, 26 % | 159 | 56-64 | 45-46 |

The faster Q4_K routine behind most of it: 4.5 to 10.8 GB/s per thread.

**Drafting from project files** ([docs/lookup.md](docs/lookup.md#what-it-saves); replay with a stand-in tokenizer and no draft model, so
indicative only). Tokens per step:

| What the model writes | Strata's lookup | With the store | Fewer steps |
|---|---:|---:|---:|
| 81 edits, file read before, with line numbers | 2.98 | 3.13 | 5 % |
| the same, plain text | 3.18 | 3.22 | 1 % |
| 88 new files | 1.36 | 1.44 | 6 % |
| 81 edits, file not in the chat (upper bound) | 1.76 | 2.70 | 35 % |

**RAM of llama-server** (27 December, 2 cores, random weights; memory of its own, without the model file):

| Server | llama.cpp's defaults / before | Now |
|---|---:|---:|
| Chat, after 10 different chats of 6,000 tokens | 1,097 MiB | 1,097 MiB |
| after 40 | 3,965 MiB, still growing (limit 8 GiB) | 1,192 MiB |
| Embeddings, model of the size of Qwen3-Embedding-0.6B, after a text of 8,000 tokens | 1,902 MiB | 1,460 MiB |

The chat model was tiny, with about Muse's cache per token. The last chat went on without being read again in both cases; the embeddings are the same.

**StepJEPA against Chain-of-Thought** ([research_notes/stepjepa](research_notes/stepjepa/README.md), 26 December): accuracy, not speed. Tiny
model of 0.7 million parameters, one seed, 3,000 steps, 200 problems per column. `*`: deeper than in training. Percent:

| Task | Method | 1 | 2 | 3 | 4* | 5* |
|---|---|---:|---:|---:|---:|---:|
| chain | StepJEPA | 32 | 24 | 28 | 16 | 13 |
| chain | StepJEPA without its extra loss | 21 | 22 | 18 | 14 | 10 |
| chain | Chain-of-Thought | 100 | 74 | 100 | 15 | 14 |
| chain | direct answer | 31 | 30 | 30 | 22 | 18 |
| pronto (50 is guessing) | StepJEPA | 50 | 47 | 60 | 50 | 47 |
| pronto (50 is guessing) | Chain-of-Thought | 51 | 46 | 57 | 52 | 48 |

### 4. Bantam: GTX 1660 SUPER

Measured by Bantam's author on 4 and 5 December: GTX 1660 SUPER 6 GB, Xeon E5-2690 v4, NVMe SSD, llama.cpp with Bantam's patches,
Qwen4-35B-A3B. The machine had 62 GB: all RAM sizes below, and 4 GB of VRAM, were imitated by filling memory. The card in this project's PC has less memory bandwidth (GTX 1660,
not SUPER). Full log: [lab notebook](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md).

**Expert cache on the card** (§5.4; UD-Q3_K_XL, 16K, 6 threads; prose / code / thinking):

| Setup | Decode | Prefill, 4K prompt |
|---|---:|---:|
| all experts on the CPU | 18.0 / 16.3 / 13.4 | 251.6 |
| with a 1,920 MiB cache | 29.4 / 27.0 / 28.6 | 270.9 |

A later run with a different prompt per repeat decoded about 10 % lower than the first cache runs (§5.6).

**By RAM and VRAM size** (§5.16, §5.17, §5.22; 16K; prose / code / thinking):

| VRAM / RAM | Model file | Decode | Prefill, 8K prompt |
|---|---|---:|---:|
| 4 GB / 16 GB | UD-IQ2_XXS | 29.5-32.6 | 209 |
| 6 GB / 16 GB | UD-IQ2_XXS | 37-40 | 501 |
| 6 GB / 24 GB | UD-IQ2_M | 34.42 / 32.44 / 33.62 | 476 |
| 6 GB / 24 GB | UD-IQ3_XXS | 29.94 / 27.35 / 29.12 | 456 |
| 6 GB / 32 GB | UD-Q4_K_XL | 21.52 / 20.03 / 20.94 | 415 |

**Long contexts** (§5.34, §5.35; last engine state; UD-IQ2_XXS unless a row says otherwise, the 512K and 1M runs UD-IQ2_M; each run found
all 3 hidden passwords, except the stopped 1M run):

| Window, VRAM | Filled tokens | Prefill | Fill time | Decode at that depth |
|---|---:|---:|---:|---:|
| 64K, 4 GB | 56.7K | 220 | 4.3 min | 22.1 |
| 128K, 6 GB | 112.8K | 293 | 6.4 min | 31.2 |
| 192K, 6 GB | 161.0K | 254 | 10.6 min | 28.8 |
| 256K, 6 GB | 212.8K | 249 | 14.3 min | 24.6 |
| 256K, 6 GB, 24 GB RAM, UD-IQ2_M | 212.8K | 237 | 15.0 min | 21.9 |
| 512K, 6 GB, 32 GB RAM | 444.5K | 125.2 | 59 min | 16.2 |
| 1M, 6 GB, 32 GB RAM | stopped at 462.9K | 87 and falling | | |

**Drafting with MTP** (§5.10, §5.28): made it slower on these cards, about -20 to -30 %, although 74-93 % of guesses were right.

### 5. Other reports

Read, not checked. Each is one person's setup.

| Who | Hardware and file | Result |
|---|---|---|
| [0xVirlx](https://github.com/0xVirlx/muse-glimmer-1.5-rtx3060-12gb) | Muse, RTX 3060 12 GB, IQ3_XXS | 21 tok/s; 146-202 on a code rewrite with drafting, 32-41 on prose; 24.5 at 256K, highest reasoning effort |
| [RustingStrata's testers](https://github.com/BenediktChlopik/bun-engine/blob/151837594e5508f46c89f0c30aa9cefa87aabdcd/third_party/rustingstrata/docs/SUPPORTED_GPUS.md) | Qwen4 UD-IQ2_XXS, GTX 1660 SUPER, 32 GB | 46.8 tok/s; 54.1 with `--mtp 1` |
| [JustMeROMs](https://github.com/JustMeROMs/Strata) | two GTX 1660 SUPER | 35-37 decode, about 86 prefill |
| [qwen4-gtx1660](https://github.com/nicoloproietti/qwen4-gtx1660) | GTX 1660 SUPER, 16 GB RAM, IQ2_S | 50-73 decode |
| [udero.io](https://udero.io/blog/running-muse-glimmer-15-30b-dflash-2-at-67-toks-with-576k-context-on-dual-rtx-3060-12gb) | Muse, two RTX 3060 12 GB, UD-Q4_K_XL, 576K window, 8-bit KV cache | 20.51 without drafting; with DFlash-2 46.68 (sampling) to 67.15 (greedy) |
| [udero.io, second post](https://udero.io/blog/muse-glimmer-30b-on-dual-rtx-3060-12gb-each) | the same cards and file, 256K window | 30 and more |
| [llamaperf report](https://llamaperf.com/report/d5012a8b-b348-4f46-bf44-969b4f44fedc) | Muse, RTX 3060 + RTX 3070, IQ4_XS, 64K, DFlash draft on the second card | 42.0 decode, 684.9 prefill |

The last three rows are as listed in issue #5; we did not read the sources. More of these, with their setups: [the plan](#-plan)
("Measured by others").

### Adding a result

Write the date, card, CPU, RAM, model file, window, prompt length, generated tokens, the command, and who measured it. Mark memory limits that
were only imitated. `bin/bun-engine bench` measures tok/s on your own PC.

</details>

## 🍴 Forks that may be faster (Strata and llama.cpp)

<details>
<summary><b>Forks and their claims</b></summary>

As of 29 December 2026 (searched on 27 December). Numbers are the authors' own: **nothing below was measured here**. **✅ = taken over, all or in part.** The versions used here: [recorded versions](#recorded-versions-29-december-2026).
**No fork found has a published speed for a 3-bit Qwen4 on a GTX 1660.** The standard engine here is itself a project from this list, [RustingStrata](#rustingstrata-the-third-engine).

### 🧭 Questionnaire: which fork is for you?

Tap your answer to open the next question.

**Which engine?**

<details>
<summary>⚡ Strata (Qwen4 with <code>--engine strata</code>)</summary>
<blockquote>

**Which cards are in the PC?**

<details>
<summary>One GTX 1660, 16 GB RAM</summary>
<blockquote>

**May the answers change a little?**

<details>
<summary>No, exact output</summary>
<blockquote>

- No fork needed. `bin/bun-engine strata build`, then `bin/bun-engine strata tune --own`: tries draft lengths, the GTX 16 switches and our patches, and keeps what is faster
- Short of RAM? `strata run` already leaves the experts in the model file ([less RAM](#less-ram)). Old chats slow to reopen? `strata run -- --conversation-cache-mib 4096`

</blockquote>
</details>

<details>
<summary>Yes, for more speed</summary>
<blockquote>

- `strata run --set STRATA_ROUTE_TAIL_SKIP=7`: Strata's own switch, skips rarely used experts that are not on the card. Its release note gave 13-16% faster answers (card not named). Off by default since 0.2.17, because users saw lower quality

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>One RTX 3060 (12 GB) alone</summary>
<blockquote>

**May the answers change a little?**

<details>
<summary>No, exact output</summary>
<blockquote>

- **Qwen4:** no fork needed. `strata build`, then `strata tune --own` tries the three kernels taken from forks (patches 01-03); check the answers with `strata check`. Patch 01 does nothing for 3-bit files. Never run on a card ([steps](#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060))
- **Muse:** `build-glimmer15`, then `muse --glimmer15`, the engine of [alesha-pro/strata](https://github.com/alesha-pro/strata) for RTX 30. Needs CUDA 13. Never run here
- Patches 07 and 08 are for cards without tensor cores, so not for this one

</blockquote>
</details>

<details>
<summary>Yes, for more speed</summary>
<blockquote>

- `strata run --set STRATA_ROUTE_TAIL_SKIP=7`, as on the GTX 1660: skips rarely used experts that are not on the card; off by default because users saw lower quality

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>Two cards in one PC</summary>
<blockquote>

- Strata splits over two cards by itself: `strata tune` tries the second card (`--split N`, `--helpers`)
- [JustMeROMs/Strata](https://github.com/JustMeROMs/Strata) measured two GTX 1660 SUPER: 35-37 tok/s answers, about 86 tok/s prompt. It is a Docker setup for Unraid

</blockquote>
</details>

<details>
<summary>An RTX 2060</summary>
<blockquote>

- **Qwen4:** no fork needed, run `strata build` and `strata tune --own` on that card too
- **Qwen3.6 only:** [moex](https://github.com/2minutos-hardware/moe) asks for RTX 20 or newer (its 68 tok/s is from an RTX 4050)

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>🦙 llama.cpp (<code>--llama</code>: Muse, Qwen4, ternary and others)</summary>
<blockquote>

**What do you have, or want?**

<details>
<summary>A mixture-of-experts model that does not fit on a 6 GB card</summary>
<blockquote>

- ✅ Already built in: the expert cache (`--moe-cache-mib`, `--moe-cache-fit`). [One Reddit post](https://www.reddit.com/r/LocalLLM/comments/1yl8ybx/qwen330ba3b_on_a_6gb_gtx_1660_super_11_to_34_toks/): Qwen3-30B-A3B IQ3_XXS on a GTX 1660 SUPER, 11 → 34 tok/s
- ✅ [tandem.cpp](https://github.com/ewhacc/tandem.cpp) builds on that cache. Its changes are in our llama.cpp (patches 11-14, `tandem-server`); never run on a GPU
- [extended-strata-moe](https://github.com/voidstackloop/extended-strata-moe): patches that bring Strata's hot-expert idea to llama.cpp. Claims up to 2x over `--cpu-moe` on cards with 8 GB and more; not compared with the built-in expert cache

</blockquote>
</details>

<details>
<summary>An old GTX 10 card</summary>
<blockquote>

- [madhajjer/qwen4-gtx1050-setup](https://github.com/madhajjer/qwen4-gtx1050-setup): llama.cpp with own Pascal kernels, about 14.5 tok/s answers on a 4 GB GTX 1050

</blockquote>
</details>

<details>
<summary>One RTX 3060 (12 GB) alone</summary>
<blockquote>

- **Muse, 3 bit:** no fork needed. `download muse-iq3`, then `muse`: the file fits the card whole. The faster kernel from [0xVirlx](https://github.com/0xVirlx/muse-glimmer-1.5-rtx3060-12gb) is in our build (they measured 12% more; [details](docs/muse.md#one-rtx-3060-alone))
- **Muse, most tok/s:** `download muse-fast`, then `muse --fast` (small draft model)
- [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) asks for 12 GB and an RTX 30: not taken, not tried

</blockquote>
</details>

<details>
<summary>A card with 16 GB or more</summary>
<blockquote>

- [shura.cpp](https://github.com/hikkian/shura.cpp): keeps a fixed set of hot experts on the card, measured on an AMD RX 7800 XT
- [moe-autopilot](https://github.com/JigSawPT/moe-autopilot): saves the list of hot experts, +19% answers with about 30 GB of video memory in use

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>🤷 I just want the faster one</summary>
<blockquote>

- For Qwen4 start with RustingStrata, the standard. On a user's GTX 1660 it wrote about as fast as Strata (28-32 against 33-34 tok/s) and read faster (343-366 against 154, perhaps partly from the cache)
- [tandem.cpp's author](https://github.com/ewhacc/tandem.cpp): with 16 GB RAM his llama.cpp won, 85 against 20 tok/s (RTX 5070 Ti, 4-bit file); with 64 GB RAM Strata led at small caches

</blockquote>
</details>

No answer here has a speed measured on your cards yet.

### Worth a test on the GTX 1660

| Fork | What the authors say | Catch | State here |
|---|---|---|---|
| [tandem.cpp](https://github.com/ewhacc/tandem.cpp) (llama.cpp) | keeps the most used experts on the card. Qwen4-35B, 16 GB RAM: 85 tok/s against 20 with Strata 0.2.30 | an RTX 5070 Ti held to 7.8 GB free, 4-bit file (UD-Q4_K_XL). With 64 GB RAM Strata was ahead on small caches. No GTX 16 tested | ✅ llama.cpp patches 11-14, never run on a GPU |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) itself (`--moe-cache-mib`, `--moe-cache-fit`) | the expert cache that tandem.cpp builds on. One Reddit post: 11 → 34 tok/s on a GTX 1660 SUPER | Qwen3-30B, not Qwen4; not checked | ✅ already in our build |
| [qwen4-gtx1660](https://github.com/nicoloproietti/qwen4-gtx1660) (settings and measurements, not a fork) | GTX 1660 SUPER, 16 GB RAM. Prompt: 89 tok/s with Strata 0.1.83, about 550 with RustingStrata 1.8.6. Answers: 50-73 tok/s with either | 2-bit file (IQ2_S). That Strata is older than the GTX 16 prompt work used here, so the prompt gap today is unknown | ✅ its RAM figures led to [`--ram file`](#less-ram): Strata left 1.5-3.8 GB of 16 free, RustingStrata over 12 |
| [JustMeROMs/Strata](https://github.com/JustMeROMs/Strata) | two GTX 1660 SUPER: 35-37 tok/s answers, about 86 tok/s prompt | needs two cards | not taken: Strata here splits over cards itself |
| [RustingStrata](https://github.com/RustingStudio/RustingStrata) (own engine, Rust) | testers: 54 tok/s on a GTX 1660 SUPER (IQ2_XXS file, 32 GB RAM) | its own licence | ✅ the [standard engine](#rustingstrata-the-third-engine) for Qwen4 and Muse, 1.9.1 with our patches; its ideas are also our Strata patches 07 and 08 |

Already in the Strata version used here: faster prompt layers for GTX 16 cards (Strata PR 9974; its author reports 2.2x prompt speed on a GTX 1660 SUPER), on without a switch.

### Forks of RustingStrata: taken over

All as [patches with a switch each](patches/rustingstrata/README.md), off by default where not said otherwise. More: [what others found](#faster-on-a-gtx-1660-or-rtx-2060-what-others-found).

| Fork | What was taken | State here |
|---|---|---|
| [eiselems](https://github.com/eiselems/RustingStrata) | the prompt buffer holds experts; expert swaps beside the next token | ✅ patches 03 and 11; no gain on an RTX 2060 |
| [helton-godoy](https://github.com/helton-godoy/RustingStrata) | SSD reader outside the CPU threads; a cache on the card for a window in RAM | ✅ patches 04 and 09; no gain on an RTX 2060 |
| [st0rer](https://github.com/st0rer/RustingStrata) | int8 prompts on an RTX 20's tensor cores | ✅ patch 06; no gain on an RTX 2060 |
| [marcomartini97](https://github.com/marcomartini97/RustingStrata) | a long window searched on tensor cores (RTX 20) | ✅ patch 32; not measured |
| [initialed85](https://github.com/initialed85/RustingStrata) | drafts also with `--parallel` | ✅ patch 33; not measured |
| [rislanov, pull request 268](https://github.com/RustingStudio/RustingStrata/pull/268) | middle layers in loops with an adapter | ✅ patch 27, `rusting run --loops`; never run with the real adapter |

### Worth a test on one RTX 3060

| Fork | What it gives | Catch | State here |
|---|---|---|---|
| [persano/dangerous-strata](https://github.com/persano/dangerous-strata) | Qwen4 kernels for RTX 30 | the int8 one does nothing for 3-bit files | ✅ Strata patches 01-03, never run on a card |
| [alesha-pro/strata](https://github.com/alesha-pro/strata), branch `muse-glimmer15-sm86` | a second Muse engine. Its [model card](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata): 54.9 tok/s at 256K without drafting, 206.7 at 128K with DFlash-2 | needs CUDA 13. Measured on an RTX 3090 held to 12 GB, not on a 12 GB card. Use Meta's or ISTA-DASLab's weights only, not the pack's refusal-removal vector (`--cvec`) | ✅ Strata patch 05, `muse --glimmer15` (no draft model yet), never run here |
| [0xVirlx](https://github.com/0xVirlx/muse-glimmer-1.5-rtx3060-12gb) (llama.cpp setup) | 21 tok/s with a 3-bit Muse, their own measurement | older llama.cpp | ✅ its kernel is llama.cpp patch 03 |
| [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) (llama.cpp) | its reference PC is an RTX 3060 12 GB with 16 GB RAM. Its README, Qwen4: 71.97 tok/s without drafting, about 190 (peak 195.3) on code with DFlash2. An article reports 154 tok/s for Muse on code, with drafting | other files: UD-IQ4_XS for Qwen4 (about 32 GB), its own conversion of Meta's INT4 weights for Muse. Users of plain Strata report [104 tok/s](https://github.com/Niko1221/Strata/issues/9603) (IQ3_XXS) on a 3060, so it is not shown that it is faster | not taken, not tried. Before a test: read source and install script, build from a pinned tag, do not pipe the installer into a shell |

### Forks for other PCs, or with other answers

| Fork | Why not on this PC | State here |
|---|---|---|
| [persano/dangerous-strata](https://github.com/persano/dangerous-strata) | kernels for RTX 30 | ✅ three taken: Strata patches 01-03 |
| [alesha-pro/strata](https://github.com/alesha-pro/strata), branch `muse-glimmer15-sm86` | Muse on RTX 30 | ✅ Strata patch 05 |
| [strata-scoria](https://github.com/dzubakin/strata-scoria) | the large gains skip experts, so the answers change | ✅ its exact parts are in Strata |
| [tuboshu-strata-sm75](https://github.com/tubsGreatVictory/tuboshu-strata-sm75) | built for two RTX 2080 Ti with NVLink; its fast mode skips experts | not taken |
| [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) (llama.cpp) | needs 12 GB of video memory and an RTX 30 | not taken |
| [Abyss](https://github.com/zephel01/Abyss) (Strata) | made for models of 100B parameters and more | not taken |
| [Strata-Pascal-Optimized](https://github.com/nkitan/Strata-Pascal-Optimized) | kernels for GTX 10 (24 tok/s with a 3-bit file on a 4 GB 1050 Ti); a GTX 16 has its own kernels upstream | not taken |
| [madhajjer/qwen4-gtx1050-setup](https://github.com/madhajjer/qwen4-gtx1050-setup) | kernels for GTX 10 | not taken |
| [mini_strata](https://github.com/keinebenutzer/mini_strata) | made for 4 GB cards, with its own 2-bit file | not taken |
| [moex](https://github.com/2minutos-hardware/moe) | asks for RTX 20 or newer; Qwen3.6, not Qwen4 | not taken |
| [FastStrata](https://github.com/Jarson1408/FastStrata) | mostly Qwen3.6; measured on an RTX 3060 laptop with 64 GB RAM | not taken |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata), [HyperStrata](https://github.com/theacidblack/HyperStrata) | no Qwen4 figures for their own engine; shown on 8 GB cards and more | not taken |
| [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) | made for RTX 50 first; its 3-bit 8 GB figures are from an RTX 3070; no GTX 16 named | not taken |
| [Basalt](https://github.com/jesdga95/basalt) | needs an RTX 50 | not taken |
| [NoTensorStrata](https://github.com/fgroo/NoTensorStrata) | despite the name, for AMD Radeon only | not taken |
| [extended-strata-moe](https://github.com/voidstackloop/extended-strata-moe) | figures from 8 GB cards and more, mostly 80-120B models | not tried |
| [shura.cpp](https://github.com/hikkian/shura.cpp), [moe-autopilot](https://github.com/JigSawPT/moe-autopilot) | shown on 16 GB cards and more | not taken |
| [chonk.cpp](https://github.com/dorucioclea/chonk.cpp) | NemoChonk-95B on 12 GB and 64 GB RAM | not taken |
| [llama.cpp-moe-cache](https://github.com/FancyVirus/llama.cpp-moe-cache) | no speed figures in its README | not taken |

</details>

## 🔬 Research ideas (December 2026)

<details>
<summary><b>Papers, with a questionnaire</b></summary>

Papers the engine could pick up. **✅ = built into an engine here,** all off by default: [the list, with what they gave](#papers-and-their-state). Everything without ✅ is not built. Numbers under "reported" are the authors' own, mostly on large GPUs.
"What if" lines apply their ratio to this project's estimates: that shows the size of the prize, not a forecast. Gains do not add up.

★ = I read passages of the paper, the others only from the abstract. **Output exact** = same text as without the change. Anything else conflicts with the
bit-exact default in [AGENTS.md](AGENTS.md) and belongs behind a switch. Effort (S days, M weeks, L months) is my guess. Changes to Strata need a patch or an upstream change.

**Two terms.** *Drafting:* a small model or a text lookup guesses the next tokens, the big model checks them all in one pass and keeps the correct ones.
*Recurrent state:* the fixed-size memory of the GDN layers. It cannot simply be rewound, which makes rollback and caching harder.

### 🧭 Questionnaire: which paper fits you?

Tap your answer to open the next question.

**What do you want most?**

<details>
<summary>📥 Faster prompt reading (input tok/s) on a GTX 1660, Strata</summary>
<blockquote>

**What can you do?**

<details>
<summary>Only change settings</summary>
<blockquote>

- **`strata tune --prompt`** tries all of this by itself until it reads 300 tok/s ([how](#1-more-toks-on-the-gtx-1660)). Never run on a card
- `strata run --set STRATA_BF16_TC=1`: the hyper-connections through fp16 instead of BF16, which this card has no hardware for; answers can differ slightly
- `strata run --prefill 8192` (or 4096): bigger pieces mean fewer passes over the experts ([Tideway](https://arxiv.org/abs/2611.14848)). Needs more video memory, which a 6 GB card may not have; answers can differ very slightly. Not tried here
- `strata run --set STRATA_PROMPT_ATTN_OLD=1`: prompt attention without tensor-core instructions; `strata tune` tries it by itself

</blockquote>
</details>

<details>
<summary>Build Strata myself</summary>
<blockquote>

- **Patch 08** (`strata build`, `strata run --own`): no tensor-core instructions in any prompt kernel, after RustingStrata. On a user's GTX 1660 our build with it read at 134-153 tok/s, the ready-made engine at 133
- **Patch 09**, `STRATA_BF16_F32=1`: the hyper-connections through FP32, the way Strata does it on a GTX 10. Never run on a card
- **Patch 07**, `STRATA_PA_F16=1`: fp16 prompt attention; answers can differ slightly

</blockquote>
</details>

<details>
<summary>Write new code</summary>
<blockquote>

- Category 11 below: stop asking which experts are needed when the piece needs nearly all of them, overlap loading with computing, keep the right experts on the card between pieces

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>⚡ Faster answers</summary>
<blockquote>

**May the output change a little?**

<details>
<summary>No, exact output</summary>
<blockquote>

- **Qwen4 on Strata, ready now:** `strata tune` tries Strata's own draft length by cost (`STRATA_SPEC_COST=1`)
- **Muse, ready now:** [LibraSpec](https://arxiv.org/abs/2608.08721), `muse --fast --draft-alpha 2.2`
- ✅ **Qwen4 on RustingStrata, ready now:** [SpecFit](https://arxiv.org/abs/2610.15417), `rusting run --specfit`; no gain on an RTX 2060
- **Not built yet:** [HybridSpec](https://arxiv.org/abs/2611.04055)

</blockquote>
</details>

<details>
<summary>Yes, with a switch</summary>
<blockquote>

- ✅ [LuckySpec](https://arxiv.org/abs/2612.19204) for Qwen4 on RustingStrata: `rusting run --set STRATA_COPRUNE=1`; no gain on an RTX 2060. For Strata not built
- GTX 16 only: fp16 prompt attention, `STRATA_PA_F16=1` (Strata patch 07, no faster on a user's GTX 1660)

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>🟩 I have one RTX 3060 (12 GB) alone</summary>
<blockquote>

**Which model?**

<details>
<summary>Qwen4 on Strata</summary>
<blockquote>

- **Ready now:** `strata tune` (draft length by cost), `strata run --lookup DIR`
- **Prompt reading:** try `strata run -- --prefill 8192`; 12 GB leaves more room for big pieces than a 6 GB card. The [skip-the-expert-question idea](https://github.com/ggml-org/llama.cpp/issues/25859) was reported on an RTX 3060, in llama.cpp; not built in Strata
- **Not measured** on a 3060 with this repository

</blockquote>
</details>

<details>
<summary>Muse</summary>
<blockquote>

- **Ready now:** `muse --fast` (3 bit plus draft model), `--draft-alpha 2.2` ([LibraSpec](https://arxiv.org/abs/2608.08721)), `--lookup DIR` ([how](docs/muse.md#--lookup-drafts-from-files-and-earlier-requests))
- **Long window:** by estimate the 3-bit file fits at 256K if nothing else uses the card ([what fits](docs/muse.md#one-rtx-3060-and-iq3_xxs-what-fits))

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>🛠️ Faster coding and agent work</summary>
<blockquote>

**Which model?**

<details>
<summary>Muse</summary>
<blockquote>

- **Ready now:** [AgSpec](https://arxiv.org/abs/2610.01108)-style lookup, `muse --lookup DIR` ([how](docs/muse.md#--lookup-drafts-from-files-and-earlier-requests))
- **Not built for Muse:** [DraftBridge](https://arxiv.org/abs/2612.23924)

</blockquote>
</details>

<details>
<summary>Qwen4 on Strata</summary>
<blockquote>

- **Opt-in patch:** [lookup drafting](docs/lookup.md), `strata run --lookup DIR`
- **Opt-in patch, no gain in one run on a GTX 1660:** [DraftBridge](https://arxiv.org/abs/2612.23924), `STRATA_DRAFTBRIDGE=1` (`strata tune --own` tries it); on RustingStrata `rusting run --bridge`
- **Not built yet:** [XGrammar-2](https://arxiv.org/abs/2601.04426) for tool calls (constrains output)

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>👥 Long chats and several users</summary>
<blockquote>

**What bothers you?**

<details>
<summary>Reopening an old chat takes long</summary>
<blockquote>

- [HiState](https://arxiv.org/abs/2610.41508), and category 4 below. In RustingStrata as `STRATA_CKPT_DIR` ([patch 21](patches/rustingstrata/README.md)); slower elsewhere on an RTX 2060

</blockquote>
</details>

<details>
<summary>Several requests at once are slow</summary>
<blockquote>

- Six papers compared for RustingStrata: [which fit](#several-users-at-once-and-faster-prompts-which-papers-fit). ✅ All six are built (patches 19 to 24)

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>🔌 More from the FPGA boards</summary>
<blockquote>

- Categories 5 (expert placement; ✅ Bevy and CCAMoE are built) and 8 (boards and links; ideas, none is built) below

</blockquote>
</details>

No answer here has a speed measured on your cards yet.

### What do you want?

| If you want | Look at | It would let you | In Strata today | In RustingStrata today |
|---|---|---|---|---|
| Faster prompt reading on a GTX 1660 | 11 | wait less before the first token | `--prefill`, patches 07 and 08 | int8 prompts, larger pieces that borrow the experts' room |
| Faster answers | 1, 2 | waste less time checking wrong guesses | MTP drafts, `STRATA_SPEC_COST` | MTP drafts, `--specfit` |
| Faster coding and agent work | 3, 9 | reuse text that is already in the chat or repository | `--lookup` (patch 04), DraftBridge (patch 06) | `--bridge` |
| Instant resume of long chats, more users | 4, 6 | keep many more sessions ready in the same RAM | snapshots of long chats (`.tfss`) | chats in RAM, `--shelf GB` on the SSD |
| Less waiting for experts | 5 | hide loading and share the work between users | expert cache in VRAM | expert cache in VRAM, patches 05 and 24 |
| Smaller files, less DDR4 traffic | 7 | fit more experts on a board or read them faster | 3-bit files are the smallest used here | the same files |
| A faster new FPGA core | 8 | use the links and DSP blocks better | not a Strata topic | not its topic |

### Papers and their state

**✅ Built.** All off by default. "No gain" is one user's tuning on an RTX 2060 with swap in use, where the same setting twice differed by 6 to 8 %, so smaller gains could not be seen.

| Paper | Issue | State |
|---|---|---|
| ✅ AgSpec-style lookup drafting | [#7](https://github.com/BenediktChlopik/bun-engine/issues/7) | built: `muse --lookup`, `strata lookup` |
| ✅ LibraSpec | #7 | built for Muse (llama.cpp patch, `--draft-alpha`) |
| ✅ DraftBridge | [#22](https://github.com/BenediktChlopik/bun-engine/issues/22) | in Strata (patch 06; no gain in one run on a GTX 1660) and RustingStrata (patch 01, `rusting run --bridge`), off by default; not for Muse |
| ✅ SpecFit, EVICT | #22 | in RustingStrata (patches 01 and 08, `rusting run --specfit`), off by default; no gain on an RTX 2060 ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)) |
| ✅ Expert Tiering, CCAMoE, PSA | none | in RustingStrata ([patches 05, 08, 09](patches/rustingstrata/README.md)), off by default; no gain on an RTX 2060 ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)) |
| ✅ CECAR, PSR, AcceptMoE | none | the same (patches 07 and 08); they change the answers, so `rusting tune` only tells what they give |
| ✅ LuckySpec | [#3](https://github.com/BenediktChlopik/bun-engine/issues/3) | in RustingStrata (patch 07, `STRATA_COPRUNE=1`), off by default, no gain on an RTX 2060 ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)); for Strata measuring tools only, the engine change is open ([plan 4](#4-luckyspec-expert-pruning-in-strata)) |
| ✅ AgentServe, Layered Prefill, FrontierReplay, HiState, BigRabbit, Ostinato, Bevy | none | in RustingStrata ([patches 19 to 24](patches/rustingstrata/README.md)), off by default; no gain on an RTX 2060 (Layered Prefill and the checkpoints of FrontierReplay and HiState were slower elsewhere) ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)) |
| ✅ [CIPHER](https://arxiv.org/abs/2310.06272) | none | in RustingStrata (patch 17) for [`pool talk`](#two-qwen4-talk-with-each-other); never run |
| ✅ [Marconi](https://arxiv.org/abs/2411.19379) | none | the idea, in RustingStrata (patch 37, `rusting run --shelf GB`): [chats stay on the SSD](#chats-on-the-ssd); never run |
| ✅ [Cycle detection for agents](https://arxiv.org/abs/2511.10650) | none | in RustingStrata (patch 45), **on by itself, only reports**: [an agent goes in circles](#agents-in-circles). Word counts instead of embeddings |
| ✅ [jepa.cpp](https://github.com/aselimc/jepa.cpp) (a program, MIT) | none | four of its ideas in our [JEPA prototype](research_notes/jepa_vla/README.md#what-we-took-from-jepacpp): no convolution, half precision with a check, features in 8 bits, search for actions. The program itself was not run |
| Tried, no advantage: StepJEPA | [#4](https://github.com/BenediktChlopik/bun-engine/issues/4) | prototype only ([plan 8](#8-stepjepa)) |

### Try first (for the 3-bit models)

1. **What is built already**, on the GTX 1660: `strata tune --own` tries DraftBridge and the draft length by cost, and only offers fp16
   prompt attention (its sums differ). One run, no new code; it needs the engine of `strata build`.
2. **LuckySpec on Qwen4 + Strata**, opt-in, ✅ built only for RustingStrata, without a gain on an RTX 2060 ([in the plan](#4-luckyspec-expert-pruning-in-strata)). *What if:* if the paper's gain carried over, the estimated 34-48 tok/s on the GTX 1660 would become about 36-54, at some risk to answer quality.
3. **HybridSpec or LibraSpec for Strata**, only if `STRATA_SPEC_COST` leaves something on the table.
4. ✅ **AgSpec-style lookup drafting:** built as an opt-in patch to Strata ([how](docs/lookup.md)). In a replay without a GPU it saved only 1-6 % of the steps
   on code edits and new files; more only for text that is not in the chat.
5. **Smaller snapshots** (PrefixChain or Tail-Replay). *Gain:* reopen old chats without reading the whole prompt again.

BITCOS helps the ternary model only, so it has moved down the list.

<details>
<summary><b>1. Verify fewer or cheaper draft tokens</b></summary>

Every guess the big model checks can wake up more experts and costs GDN time, even if it is thrown away. These spend that time better.

#### [HybridSpec](https://arxiv.org/abs/2611.04055) ★

- **What it does:** Decides per step how many guesses to check. After the first expert router it knows which experts the last guess needs, and drops it if they are too expensive. Also checks the GDN layers for all guesses in parallel.
- **What you get:** Reported 1.30-1.33x over checking every guess, on three GDN + expert models. *What if:* the new core's 82-101 code tok/s becomes about 107-134. Less would carry over if the step length is already well chosen.
- *Output exact · effort M*

#### ✅ [SpecFit](https://arxiv.org/abs/2610.15417) ★

- **Here:** built in [RustingStrata](patches/rustingstrata/README.md), off by default: `rusting run --specfit` (patches 01 and 08). No gain on a user's RTX 2060. Not for Strata.
- **What it does:** Guesses form a tree of alternatives. It picks the branches with the most expected correct tokens per millisecond, so two guesses that share experts are cheaper than two that do not.
- **What you get:** Reported up to 21.6 % faster than the same drafter without it. Lets you check several alternatives without paying for every expert.
- *Output exact · effort M*

#### [EcoSpec](https://arxiv.org/abs/2607.12696)

- **What it does:** Prefers guesses that reuse experts already selected.
- **What you get:** Reported up to 1.62x on much larger models. Fewer expert reads per accepted token.
- *Output exact · effort M*

#### ✅ [LuckySpec](https://arxiv.org/abs/2612.19204)

- **What it does:** While checking several guesses, skips experts that hardly matter for the result. No training needed.
- **What you get:** Reported +5.9-12.3 % decode on Qwen4-35B-A3B in Strata on a 24 GB L4, your model family and engine. Your cards are smaller, so measure it.
- **Here:** built in [RustingStrata](patches/rustingstrata/README.md), off by default: `STRATA_COPRUNE=1` (patch 07). No gain on a user's RTX 2060. For Strata only [measuring tools](research_notes/luckyspec/README.md).
- ***Lossy** · effort S-M*

#### ✅ [LibraSpec](https://arxiv.org/abs/2608.08721)

- **What it does:** Uses the drafter's own confidence to choose how many guesses to send. No training.
- **What you get:** Short steps on hard text, long steps on predictable code. The cheapest way to test adaptive length here.
- **Here:** built for Muse, off by default: `muse --fast --draft-alpha 2.2` ([how](docs/muse.md#--draft-alpha-draft-length-by-confidence)). Not for Strata.
- *Output exact · effort S*

#### [Sparse-MoE speculation model](https://arxiv.org/abs/2610.38981)

- **What it does:** A formula for how many different experts a group of guesses activates.
- **What you get:** Reported error below 4 %. Makes `estimate_newcore.py` more trustworthy before you spend money on boards. No speed gain by itself.
- *Planning tool · effort S*

</details>

<details>
<summary><b>2. Better drafts</b></summary>

More correct guesses per step mean more tokens per pass over the weights. All of these need a drafter trained for your model, except where noted.

#### [LongSpark](https://arxiv.org/abs/2609.37029) ★

- **What it does:** A drafter that reads a small fixed-size summary of the chat, not all of it, so it does not slow down as the chat grows.
- **What you get:** Reported: drafting stays near 3.5 ms from 32K to 128K, while DSpark grows from 6.3 to 13.8 ms. Long chats keep their speed and the drafter needs far less VRAM.
- *Output exact · effort L (training)*

#### [D3D](https://arxiv.org/abs/2611.06425)

- **What it does:** The drafter does not wait for the big model's result, so drafting and checking overlap.
- **What you get:** Reported 5.0x over plain decoding where DFlash gets 4.0x (Qwen3-8B). Here: the GPU could guess while the boards check.
- *Output exact · effort L (training)*

#### [D-Loop](https://arxiv.org/abs/2610.06011)

- **What it does:** Runs the drafter a second time to repair the end of a guessed block, where mistakes pile up.
- **What you get:** Longer correct runs without a bigger drafter.
- *Output exact · effort L (training)*

#### [DraftExpert](https://arxiv.org/abs/2607.24434)

- **What it does:** Trains one tiny extra expert per layer and drafts with the big model itself. Also tells which experts to load next. Already cited in the reports.
- **What you get:** Reported 1.45x decode with experts offloaded. No separate draft model in VRAM.
- *Output exact · effort L (training)*

</details>

<details>
<summary><b>3. Free drafts for code and agents</b></summary>

When a model edits a file, much of the output is a copy of text it has seen. Looking it up costs almost nothing. `speculative.cpp` already does a simple form of this.

#### ✅ [AgSpec](https://arxiv.org/abs/2610.01108) ★

- **What it does:** Searches the session and the opened files, not only the current prompt, and learns how long a copy to try.
- **Here:** built, off by default: [docs/lookup.md](docs/lookup.md) for Strata, `muse --lookup DIR` for [Muse](docs/muse.md#--lookup-drafts-from-files-and-earlier-requests). Small gain so far on Strata, because it already looks up the chat itself.
- **What you get:** Reported: a coding benchmark went from 2.72x to 3.61x over plain decoding (Gemma3-27B, 16 parallel requests). Faster file rewrites in coding agents. Expect less for one user and for plain chat.
- *Output exact · effort M*

#### [CalTree-LR](https://arxiv.org/abs/2612.31111)

- **What it does:** A tiny model (29 parameters) estimates how likely each looked-up continuation is, and builds a tree instead of one guess.
- **What you get:** A second chance when the most recent match is wrong. Needs tree checking in the engine first.
- *Output exact · effort S-M*

#### [Trajectory retrieval](https://arxiv.org/abs/2610.07350)

- **What it does:** Finds near matches in the model's own earlier reasoning.
- **What you get:** Helps long thinking phases, where the model repeats itself with small changes.
- *Output exact · effort S-M*

</details>

<details>
<summary><b>4. Recurrent state: rollback, snapshots, prefix cache</b></summary>

The engine already saves snapshots of long chats (`.tfss`), including about 60 MiB of GDN state each. These make snapshots smaller, or drafting with GDN cheaper.

#### [Tail-Replay](https://arxiv.org/abs/2608.30310) ★

- **What it does:** Saves no GDN state. On resume it rebuilds it from only the last 5-10 % of the old prompt.
- **What you get:** Reported 92.8-99.9 % of full quality and up to 14.3x faster first token at 32K. At 32K that means replaying about 1.6-3.3K tokens. You can also reuse any shared opening, not only saved points.
- ***Approximate** · effort M*

#### [PrefixChain](https://arxiv.org/abs/2611.40264)

- **What it does:** Stores GDN snapshots as small differences from each other.
- **What you get:** Reported 31-56x smaller. *What if:* 60 MiB becomes about 1-2 MiB, so the cache holds far more chats.
- ***Lossy** · effort M*

#### [TreeWY](https://arxiv.org/abs/2608.20961)

- **What it does:** Checks a tree of guesses without keeping a full GDN state for each branch.
- **What you get:** Wider trees in the same memory. The authors report it can cost a few percent when memory is not tight.
- *Method for tree drafting · effort M-L*

#### [LumoTree](https://arxiv.org/abs/2609.23900)

- **What it does:** Keeps only the changed parts of the state per branch and replays the accepted path.
- **What you get:** A design to copy for the new core's sequencer, which is not built yet.
- *Method for tree drafting · effort L*

#### [CoPI](https://arxiv.org/abs/2612.23679)

- **What it does:** Replays accepted updates in hardware right next to the state memory.
- **What you get:** Reported (simulation only) up to 22.6 % faster checking. A pattern for `nc_gdn_mem.sv`.
- *Hardware idea · effort M*

#### [SinkState](https://arxiv.org/abs/2611.14246)

- **What it does:** Keeps the GDN state compressed all the time, not only when saved.
- **What you get:** Reported up to 2.6x less state memory and up to 1.58x decode. More user slots on each board.
- ***Lossy** · effort L*

</details>

<details>
<summary><b>5. Expert placement and offload</b></summary>

The boards and GPUs cannot hold everything. When a needed expert is elsewhere, something waits.

#### [H-OPT](https://arxiv.org/abs/2612.35846)

- **What it does:** Drafts further than it checks, only to learn which experts will be needed soon, and keeps or loads those.
- **What you get:** Reported 3.3-17.5 % less time per token. Fewer stalls on cache misses.
- *Output exact · effort M*

#### ✅ [Bevy](https://arxiv.org/abs/2611.04794)

- **Here:** built in [RustingStrata](patches/rustingstrata/README.md), off by default: `STRATA_RUN_AHEAD=1` with `--parallel` (patch 24). No gain on a user's RTX 2060.
- **What it does:** With several users, runs those whose experts are ready and loads for the others meanwhile.
- **What you get:** Reported up to 3.46x llama.cpp throughput. `serve --users 4` would gain total speed, not single-chat speed.
- *Output exact · effort M*

#### [Apto](https://arxiv.org/abs/2611.01859)

- **What it does:** CPU and GPU take experts from opposite ends of one queue, so whoever is free does more.
- **What you get:** The split adjusts itself when `dual` or other programs use the CPU. Less hand tuning.
- *Output exact · effort S-M*

#### [Mira](https://arxiv.org/abs/2609.38090)

- **What it does:** Predicts the experts of the next layer and sends them early, compressed.
- **What you get:** Reported 5.71x throughput on a memory-starved GPU. Strata already does much of this kind of work, so expect far less.
- *Small quality loss · effort M*

#### ✅ [CCAMoE](https://arxiv.org/abs/2611.28550)

- **Here:** built in [RustingStrata](patches/rustingstrata/README.md), off by default: `STRATA_CACHE_DRAFT=N` (patch 08). No gain on a user's RTX 2060. Not built: loading experts early.
- **What it does:** Drafts with only the experts already in the cache, so no separate draft model is needed.
- **What you get:** Reported up to 2.33x lower latency. Frees draft-model VRAM for more hot experts.
- On an RTX 3080 10 GB with PCIe 3.0: 1.34x. For small cards see [what papers add](#faster-on-a-gtx-1660-or-rtx-2060-what-papers-add).
- *Output exact · effort L*

</details>

<details>
<summary><b>6. Long context and attention</b></summary>

Every token reads back parts of the conversation memory (the KV cache). It grows with chat length.

#### [ReTopK](https://arxiv.org/abs/2607.27692)

- **What it does:** Attention reads only the most relevant entries. Instead of searching the whole history each time, this reuses the last candidates and searches fully now and then.
- **What you get:** Reported 3.07x faster attention at 128K than exact Top-K, at 0.5 % worse perplexity than it. Against full attention, which this engine uses, the paper's table shows clear quality loss at 64K and more, so it is [not built](docs/muse.md#not-taken-over).
- ***Approximate** · effort M-L*

#### [KVSeal](https://arxiv.org/abs/2611.40469)

- **What it does:** Compresses the KV cache without losing a bit.
- **What you get:** Reported about 1.3x smaller. *What if:* the 1.4 GiB at 128K becomes about 1.1 GiB. Your Q8 cache may compress differently.
- *Output exact · effort M*

#### [JSSA](https://arxiv.org/abs/2610.19026)

- **What it does:** Picks single tokens to read, more finely than block selection.
- **What you get:** Reported up to 6.43x decode at 128K on a B200. A large change for a small machine.
- ***Approximate** · effort L*

</details>

<details>
<summary><b>7. Fewer bytes per weight</b></summary>

Speed here is limited by how fast DDR4 can deliver weights. Fewer bytes mean more speed or more experts per board.

#### [BITCOS](https://arxiv.org/abs/2609.16338) ★

- **What it does:** Stores ternary weights as a bitmap of non-zeros plus their signs. Same values, different layout.
- **What you get:** Only helps with many zeros. At 50 % zeros it needs 1.5 bits instead of 1.6, about 6 % less. Reported up to 1.18x on CPU and 1.27x on GPU. **Count first:** below 40 % zeros there is no gain.
- *Output exact · effort S to check*

#### [MINE](https://arxiv.org/abs/2611.09424)

- **What it does:** Compresses weights like a zip file and unpacks them while computing.
- **What you get:** Lossless and made for one user at a time, your case. An unpacker in FPGA logic would be new work, and the gain on your files is unknown.
- *Output exact · effort L*

#### [LazyWeights](https://arxiv.org/abs/2611.17108)

- **What it does:** Re-tunes quantized weights so they compress well, then Huffman-codes them.
- **What you get:** Fewer bytes to read with fixed-format kernels. Needs re-quantizing the model.
- ***Changes weights** · effort L*

#### [Mixture-of-Quants](https://arxiv.org/abs/2612.23031) ★

- **What it does:** Computes each token at 4 bits. If the two best candidates are nearly tied, computes it again at 8 bits.
- **What you get:** Reported: the tie test predicts disagreements well, also on Muse Glimmer 30B, and about 31 % redone tokens recovered 8-bit accuracy. Better answers at close to low-bit speed. Needs both precisions stored.
- ***Near high precision** · effort M-L*

#### [ProQuant](https://arxiv.org/abs/2610.30779)

- **What it does:** A better way to squeeze experts to very few bits, done once, offline.
- **What you get:** Better answers from the same file size, with no engine change if the format stays the same.
- ***Changes weights** · effort M*

</details>

<details>
<summary><b>8. Boards, links, FPGA arithmetic</b></summary>

These matter for the unfinished new core.

#### [BASIL](https://arxiv.org/abs/2612.19859)

- **What it does:** Sends one stream of weights to several token units on a small FPGA. Already cited in the reports.
- **What you get:** A working design to compare `nc_mvu.sv` against.
- *Output exact · effort M*

#### [flash-comm](https://arxiv.org/abs/2611.06634)

- **What it does:** Data carries its own "ready" mark, so no separate wait step is needed.
- **What you get:** A check for `nc_xchg.sv` and the GPU mailbox, which work in a similar way. Possibly lower exchange time.
- *Output exact · effort S*

#### [SiFAR](https://arxiv.org/abs/2607.08973)

- **What it does:** Adds up partial results across GPUs without a synchronization step.
- **What you get:** Ideas to cut waiting when boards combine partial sums.
- *Output exact · effort S-M*

#### [Cruella](https://arxiv.org/abs/2611.27323)

- **What it does:** One arithmetic unit for two number formats, with two multiplications per DSP block.
- **What you get:** On their board 23 % fewer DSPs than separate units. Yours has about 90 spare, so the idea matters more than the number.
- *Hardware idea · effort M*

#### [HeteroLLM](https://arxiv.org/abs/2612.15731)

- **What it does:** A tool that splits a model between GPU and FPGA by itself. Already cited in the reports.
- **What you get:** Test other splits without writing device code for each.
- *Output exact · effort L*

</details>

<details>
<summary><b>9. Agents and tool calls</b></summary>

An agent alternates between writing and waiting for tools.

#### [XGrammar-2](https://arxiv.org/abs/2601.04426)

- **What it does:** Forces output to follow the format of a tool call, switching formats on the fly.
- **What you get:** Tool calls that always parse. Characters the format dictates can also be skipped or drafted for free.
- *Constrains output · effort M*

#### [Speculative pre-positioning](https://arxiv.org/abs/2606.29565)

- **What it does:** While the session is idle, decodes ahead to the next point where a decision is needed.
- **What you get:** A faster first token on the next turn, paid for with power while idle.
- *Check exactness in the paper · effort M*

#### [TomasuLLM](https://arxiv.org/abs/2609.38201)

- **What it does:** Predicts the next tool calls and runs them early in isolated copies.
- **What you get:** Shorter agent runs when builds and tests are slow. It belongs in the agent, not in the engine.
- *Agent side · effort L*

</details>

<details>
<summary><b>10. Most noticed new engine papers (added 2026-12-26)</b></summary>

From a later search for popular papers ([report, in German](reports/Inference%20engine%20papers%202026.md)). Upvotes are from Hugging Face, stars from GitHub, both
as of 2026-12-26. None of the six reports a measurement on an RTX 3060.

#### [SpecPilot](https://arxiv.org/abs/2611.02501) · 242 stars, 20 upvotes

- **What it does:** Agents tune speculative decoding for one deployment. They found tree verification for hybrid recurrent models, batching methods and a lossless 12-bit weight format.
- **What you get:** Reported speedup over plain decoding rises from 4.46x (released system) to 10.87x for one request. Muse Glimmer with DFlash2 is among the setups, on a much larger GPU.
- *Output exact · effort L*

#### [ReSink](https://arxiv.org/abs/2612.32186) ★ · 71 upvotes

- **What it does:** Stops hybrid models from looping after old KV entries are dropped while the recurrent state is kept.
- **What you get:** Matters only if the engine drops KV at 256K, which is not checked for Strata. Reported under 0.7 % extra latency.
- *Changes output compared with full KV · effort S*

#### [FreeToken](https://arxiv.org/abs/2608.16157) ★ · 18,144 stars, 109 upvotes

- **What it does:** MoE serving on personal machines that shifts experts and work between CPU and GPU to fit the hardware and the workload.
- **What you get:** A yardstick for Strata more than something to copy.
- *Output can depend on where experts run ([IsoMoE](https://arxiv.org/abs/2611.27604)) · effort L*

#### ✅ [BigRabbit](https://arxiv.org/abs/2612.22935) ★ · no popularity signal found

- **Here:** built in [RustingStrata](patches/rustingstrata/README.md), off by default: `STRATA_RIGHT_SIZE=1` with `--parallel` (patch 22). No gain on a user's RTX 2060.
- **What it does:** Keeps changing how many requests run together, because request state and expert cache share the GPU memory.
- **What you get:** Reported up to 1.75x the decode throughput of "Strata" on consumer GPUs. That this is the Strata used here is likely, not confirmed.
- *Exactness not checked · effort M*

#### ✅ [HiState](https://arxiv.org/abs/2610.41508) ★ · no upvote count

- **Here:** built in [RustingStrata](patches/rustingstrata/README.md), off by default: `STRATA_CKPT_DIR=DIR` (patch 21). It was slower elsewhere on a user's RTX 2060.
- **What it does:** Keeps old recurrent checkpoints on SSD and KV entries in fast memory.
- **What you get:** Faster first token when an agent goes back to an earlier context. Reported up to 5.73x on p99 against vLLM-Marconi.
- *Output exact (my assessment) · effort S-M*

#### ✅ [DraftBridge](https://arxiv.org/abs/2612.23924) · no popularity signal found

- **What it does:** Uses the first drafted tokens to find matching places in the context and verifies them together with the draft as one tree.
- **What you get:** Reported 1.05-3.83x over the same drafter on code editing, on 8B models. No training, but it needs tree verification.
- **Here:** built for Strata, off by default: `STRATA_DRAFTBRIDGE=1` (patch 06), and in [RustingStrata](patches/rustingstrata/README.md): `rusting run --bridge` (patch 01). No gain on a user's GTX 1660 (Strata) and RTX 2060 (RustingStrata). Not for Muse.
- *Output exact · effort M*

</details>

<details>
<summary><b>11. Reading prompts faster on a GTX 1660, Strata (added 2026-12-27)</b></summary>

Measured by a user with our setup: [about 137 tok/s](https://github.com/BenediktChlopik/bun-engine/issues/23) reading against 32-34 writing. Which part of
reading is slow on this card (kernels, loading experts, or the CPU) is **not measured**; `strata tune --prompt` shows it, so the right idea gets built. One hint: a file
of half the size (Strata's own formats) read only 8 % faster there (135 against 124 tok/s), so loading experts is probably not the main part.
None of the reports below is for a GTX 16 running Strata.

#### [Tideway](https://arxiv.org/abs/2611.14848) ★

- **What it does:** Uses one memory layout while reading and another while answering. Loads the next layer's experts while this one computes, and keeps experts in RAM from one prompt piece to the next.
- **What you get:** Reported 2.40x faster first token on average over the best other system, on a much larger model. Its lead grows with the piece size, from 1.18x at 1K to 1.57x at 8K tokens.
- *Output exact (my assessment) · effort L*

#### [Myla](https://arxiv.org/abs/2612.13878) ★

- **What it does:** Made for GTX 10 and RTX 20 era cards. Per layer it decides which missing experts the CPU computes and which are sent to the card, so that both finish together.
- **What you get:** Reported 1.24x (long prompts) and 1.55x (short ones) faster reading than sending every missing expert. Its int8 kernel uses the same `dp4a` instruction as patch 08.
- *Int8 math, compare the answers · effort M-L*

#### [Skip the expert question for large pieces](https://github.com/ggml-org/llama.cpp/issues/25859) (a GitHub issue, not a paper)

- **What it does:** A piece of 2048 tokens needs nearly all experts anyway. So do not wait for the list; send whole layers one ahead of the computation. Strata would need its own version.
- **What you get:** Its author reports 1143 to 1880 tok/s with identical tokens, in llama.cpp on an RTX 3060 with PCIe 4.0. Another user in the thread saw no gain from the overlap alone.
- *Output exact · effort M, first check what Strata already does here*

#### [MoE-CORE](https://arxiv.org/abs/2610.01950) ★

- **What it does:** Two buffers each hold a whole layer's experts and take turns while the prompt is read.
- **What you get:** No reading figure seen. Needs video memory for two layers of experts, probably too much for 6 GB.
- *Output exact · effort L*

#### [DuoServe-MoE](https://arxiv.org/abs/2509.07379) and ✅ [Ostinato](https://arxiv.org/abs/2611.11533)

- **What they do:** DuoServe-MoE fetches experts differently for reading and answering. Ostinato targets the short prompts between an agent's tool calls.
- **What you get:** Only the abstracts were read; no figure taken.
- **Here:** Ostinato is built in [RustingStrata](patches/rustingstrata/README.md), off by default: `STRATA_SHORT_CPU=N` (patch 23). No gain on a user's RTX 2060. DuoServe-MoE is not built.
- *Effort M-L*

</details>

</details>

## 📋 Plan

<details>
<summary><b>Open work, in order</b></summary>

Open work only: finished items are deleted here. What is finished is described in this README, [Installation](#-installation) and [docs](docs/). All tok/s are
estimates unless marked as measured.

**Target PC: NixOS, GTX 1660 6 GB (sometimes an RTX 2060), 16 GB RAM.** 3-bit models only ([ADR 0008](docs/decisions/0008-three-bit-first.md)).
Steps that need an RTX 3060 or more RAM are at the end. The 1660 has no tensor cores.
**Use:** coding and agents, general chat, long contexts up to 256K.
**Measured there so far:** nothing. On a user's two PCs Qwen4 runs: a GTX 1660 that had 31 GiB of RAM when it was measured ([figures](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)) and an RTX 2060 with 15.4 GB ([figures](#rtx-2060-measured)). Since 29 December both are planned with 16 GB: [what that means](#bottlenecks).

**Order** (first: the JEPA handoff, then more tok/s on the 1660, then one binary and one command line):

0. [JEPA embeddings and A2A for robotics and VLA](#0-knowledge-handoff-jepa-embeddings--a2a-für-robotik--vla)
1. [More tok/s on the GTX 1660](#1-more-toks-on-the-gtx-1660)
2. [One binary, few commands](#2-one-binary-few-commands)
3. [Qwen4 with Strata, for coding](#3-qwen4-with-strata-for-coding)
4. [LuckySpec](#4-luckyspec-expert-pruning-in-strata)
5. [Coding LoRA](#5-coding-lora-issue-2)
6. [Embeddings](#6-embeddings)
7. [Speech](#7-speech)
8. [StepJEPA](#8-stepjepa)

Later, needs more than the 1660:

9. [Muse ternary hybrid on the RTX 3060](#9-muse-ternary-hybrid-on-the-rtx-3060)
10. [Muse through Strata](#10-muse-through-strata)
11. [A 100B+ model on three cards](#11-a-100b-model-on-three-cards)

The [FPGA boards](#fpga-boards-optional) are optional. Papers: [what is built](#papers-and-their-state). Also here:
[built, never run for real](#built-never-run-for-real) and [what the issues left open](#from-the-issues).

### 0. Knowledge Handoff: JEPA (Embeddings & A2A) für Robotik & VLA

Gebaut als eigener Prototyp in PyTorch neben den Engines: [research_notes/jepa_vla](research_notes/jepa_vla/README.md). **Bisher nur mit einem kleinen,
selbst trainierten JEPA und einem simulierten Arm geprüft**, nicht mit den echten V-JEPA-2-Gewichten und nicht mit einem Roboter.

- [ ] Echte Gewichte: `inspect --encoder facebook/vjepa2-vitl-fpc64-256`, auch die Zeit pro Bild auf der GTX 1660. Im Simulator war das JEPA-Training
      **kein Vorteil**: ein untrainierter Encoder war genauso gut.
- [ ] Eigene Teleoperation-Daten. Im Simulator reichten 100 Demos pro Aufgabe nicht (12 % Erfolg), 1000 schon.
- [ ] [`pool talk`](#two-qwen4-talk-with-each-other) (zwei Qwen4 unterhalten sich in Vektoren, JEPA hört zu) auf dem PC laufen lassen: was die
      Prüfung vor dem ersten Gespräch sagt (versteht Qwen4 die Vektoren?), dann ob JEPA nach
      fünf Gesprächen besser rät als die einfachen Vergleiche, und ob 0,9 als Grenze für „nichts Neues“ passt.
- [ ] Dem Arm ein Zielbild geben (`plan`), statt ihm vorzumachen, wie es geht: gebaut und am simulierten Arm probiert. Er erreichte
      das Ziel in 6 von 20 Szenen ([Zahlen](research_notes/jepa_vla/README.md#bringing-the-arm-to-a-picture)), mit Vorführungen gelernt waren es 100 %. Offen: länger trainieren, echter Encoder.
- [ ] Den Planer (`start rusting`, dann `agents --order "..."`) mit dem echten Qwen4 laufen lassen.

#### Was JEPA hier bringen kann und was nicht (recherchiert am 29. Dezember 2026)

Ganzer Bericht: [JEPA hilft hier beim Sehen, nicht beim Tempo](<reports/JEPA Nutzen für bun engine.md>), Quellen in den [Notizen](<research_notes/JEPA Nutzen für bun engine/>). StepJEPA war ausgenommen. **Nichts davon ist auf unseren Karten gemessen.**

**Was uns bremst, nach Gewicht:**

1. **Falscher Engpass:** Zeit kosten bei uns lange Prompts und Experten, nicht das Sehen. Einen Weg zu mehr tok/s haben wir nicht gefunden.
2. **Keine Brücke zu Qwen4:** [V-JEPA-LM](https://arxiv.org/abs/2611.17831) hat dafür das ganze Sprachmodell mittrainiert, 229 bis 648 Stunden auf einer H100.
3. **Kein Platz:** neben Qwen4 mit 256K sind auf 6 GB nur etwa 60 MB übrig (simuliert). Jedes JEPA auf der Karte verdrängt Experten.
4. **Freier Text lässt sich schlecht vorhersagen** ([JEPA Paradox](https://arxiv.org/abs/2607.23531)), siehe [`pool talk`](#two-qwen4-talk-with-each-other).
5. **Keine Roboterdaten.** Und unser eigener Test konnte nichts zeigen: Mit 1.000 Vorführungen schafften beide Encoder 100 %, mit 100 nur 12 und 14 %.

Gewichte und Programme fehlen dagegen **nicht** mehr: [jepa.cpp](https://github.com/aselimc/jepa.cpp) läuft ohne Python. Seine Tricks stecken jetzt in unserem [Prototyp](research_notes/jepa_vla/README.md#what-we-took-from-jepacpp).

| Lohnt sich | Warum | Aufhören, wenn |
|---|---|---|
| **klein testen:** gespeicherte V-JEPA-2-Merkmale auf dem Roboter-Datensatz LIBERO (RTX 3060) | mit einem Zehntel der Daten 25,8 → 41,0 %, DINOv2 nur 31,2 % ([JEPA-VLA](https://arxiv.org/abs/2602.11832)) | weniger als 5 Punkte vor DINOv2 |
| **klein testen:** Wecker für Kamerabilder, damit Qwen4 nur bei Wichtigem liest | erkennt Bewegungsrichtung besser als SigLIP (80,8 gegen 65,3 %, V-JEPA-LM) | nicht weniger Fehlalarme als ein einfacher Pixelvergleich |
| **lassen:** JEPA-Verluste für Qwen4, VL-JEPA, Bildschirme und Dokumente, Serverlast, Ausbau von `pool talk` | kein gesicherter Gewinn oder keine Gewichte | |

**Ohne JEPA besser gelöst:** [Schleifen von Agenten](#agents-in-circles) (jetzt gebaut), [DFlash2](#rusting-dflash) (jetzt im Tuner), Änderungen im Kamerabild mit einem Pixelvergleich und das Vorauslesen von der SSD ([offen](#bottlenecks)).

**Idee für später** (gredo11dev, [#27](https://github.com/BenediktChlopik/bun-engine/issues/27)): JEPA als Ersatz oder Ergänzung für Chain-of-Thought bei der Kommunikation von Modell zu
Modell. Dazu passen [StepJEPA](#8-stepjepa) (latentes Schließen statt CoT; im ersten Versuch hier ohne Vorteil) und Plato's Key unten
(Hidden States zwischen Modellen übertragen). Nichts gebaut.

#### Kernfokus: Embeddings & A2A

- **JEPA-Embeddings:** Vortrainierte JEPA-Backbones (z. B. V-JEPA / I-JEPA) liefern latente Raum-Zeit-Repräsentationen (`z_vis`) statt Pixel-Rekonstruktionen. Sie sind robuster gegen Rauschen, aber nicht direkt semantisch auf Sprache oder Motorräume ausgerichtet.
- **Kein rohes Ankoppeln:** Externe Embeddings (Text `e_txt`, Propriozeption `q_t`, Aktionen `e_act`) dürfen nicht unkalibriert direkt an `z_vis` gehängt werden (Dimensionen, Normen, Zeitachsen und Repräsentationsräume weichen ab).
- **A2A-Schnittstellen (Alignment / Adapter-to-Action & Agent-to-Agent):**
  - **Alignment / Adapter-to-Action:** Projektions-MLPs + `LayerNorm` + Cross-Attention/Fusion übersetzen `z_vis` + `e_txt` + `q_t` in den Aktionsraum des Policy-Heads (ACT, Diffusion, Flow Matching).
  - **Action- / Predictor-Conditioning:** `e_act` über AdaLN/FiLM/Cross-Attention in den Predictor einspeisen, um zukünftige latente Zustände zu schätzen.
  - **Agent-to-Agent (A2A):** Falls ein Planner/VLM-Agent Subgoals oder Aktionspläne an einen JEPA-Ausführungsagenten übergibt, über standardisierte Embedding-/Token-Verträge (inkl. Versionierung, Masking-Info und Zeithorizont) entkoppeln.

#### Zielarchitektur (Hybrid-VLA)

1. **JEPA-Encoder (frozen / optional LoRA):** Erzeugt `z_vis` (Patch-Sequenz über Zeit/Raum).
2. **Embedding-Bridge:** Separate Projektoren für Text (`e_txt`), Zustand (`q_t`) und Ziel-/Plan-Tokens auf `d_model` mit `LayerNorm` vor Fusion.
3. **A2A-Layer:**
   - *Intra-Stack (Adapter-to-Action):* Fusioniert `z_vis`, `e_txt`, `q_t` -> Policy-Head (`ACT` / `Diffusion` / `Flow Matching`).
   - *Inter-Agent (Agent-to-Agent):* Übergibt Aufgaben-Embeddings / Rollout-Feedback zwischen Planer-Agent und Steuer-Agent.
4. **Predictor (optional):** Action-conditioned latent rollouts für Planung/Simulation.

#### Kritische Checks & Failure Modes

- **Embedding-Drift / Norm-Dominanz:** Unnormierte Vektoren überschreiben Attention -> `LayerNorm` und getrennte Learning Rates erzwingen.
- **Frozen Encoder + Token-Injection:** Fremde Embeddings nicht direkt in eingefrorene JEPA-Attention-Blöcke injizieren (OOD-Risiko); lieber am Output oder im Predictor ansetzen.
- **Latenz / Frequenz:** Bei 30–50 Hz Action Chunking nutzen; A2A-Kommunikation asynchron vom Control-Loop trennen.
- **Vertragsprüfung bei A2A:** Shape, `dtype`, Zeitstempel/Horizon und Frame-of-Reference (z. B. Kamera vs. Roboterbasis) bei jedem Handoff validieren.

#### Ergänzung: eigene VLA-Architektur auf JEPA-Basis

**Was ist JEPA?** Eine selbstüberwachte Architektur (u. a. I-JEPA für Bilder, V-JEPA für Videos), die nicht einzelne Pixel rekonstruiert,
sondern abstrakte latente Repräsentationen maskierter oder zukünftiger Bereiche vorhersagt.

**Warum für Robotik?** Filtert unwichtiges Rauschen (Licht, Hintergrund, Texturen) heraus, legt den Fokus auf räumlich-zeitliche Dynamik statt
auf fotorealistische Generierung und rechnet sparsamer als pixelbasierte Video-World-Models.

**Einordnung im Robotik-Stack**

- **Reines VLA:** Bild + Sprache -> direkte Motoraktion (Policy).
- **World Model (z. B. JEPA mit Predictor):** Zustand + (optional) Aktion -> zukünftiger latenter Zustand.
- **WAM / hybrider Eigenbau:** JEPA als visuelles Backbone/World Model, daran eine Policy und optional Sprache.

**Bausteine** (JEPA selbst vorzutrainieren ist extrem rechenintensiv, also vortrainierte Gewichte koppeln)

1. **Encoder:** eingefrorener (oder per LoRA angepasster) V-JEPA liefert `z_vis`; der Predictor ist optional.
2. **Sprache:** JEPA versteht keine. Externen, eingefrorenen Text-Encoder anbinden (SigLIP, CLIP oder kleines Sprachmodell) -> `e_txt`.
   Bei 1-2 festen Aufgaben kann Sprache zunächst wegbleiben.
3. **Fusion:** kleine Projektions-MLPs + `LayerNorm` auf eine Dimension, dann Cross-Attention oder Sequenz-Konkatenation; im Predictor
   `e_act` über AdaLN, FiLM oder Cross-Attention.
4. **Action-Head:** MLP / ACT (schnell, stabil, gut für Einstiegs-Setups wie Desktop-Arme im LeRobot-Ökosystem) oder Diffusion Policy /
   Flow Matching (besser für multimodale Bewegungsbahnen).

**Stolpersteine** (zusätzlich zu den Checks oben)

- Große ViT-Backbones können für 30-50 Hz zu langsam sein: Action Chunking (einmal inferieren, 10-50 Schritte abfahren) oder kleinerer Encoder.
- `d_model`-Mismatch zwischen externen Embeddings und JEPA-Tokens.
- Zu hohe Lernraten auf neuen Projektionen destabilisieren den Policy-Head.

**MVP, genauer**

1. Vortrainierten V-JEPA-Encoder einfrieren.
2. Kleines 2-Layer-MLP + `LayerNorm` für Text- und Zustands-Embeddings bauen.
3. Mit `z_vis` fusionieren und einen ACT- oder Diffusion-Head auf eigenen Teleoperation-Daten trainieren (z. B. 50-100 Demos pro Aufgabe).
4. Erst wenn das stabil läuft: Predictor für latentes Action-Conditioning oder LoRA-Finetuning.

#### Papers: gemeinsame Repräsentationen (Platonic Representation Hypothesis)

Ausgewertet am 28. Dezember 2026: Plato's Key, und von den vier PDFs jeweils die ersten 100.000 Zeichen. **Gebaut ist aus der rechten Spalte nur, was dort steht.**

| Paper | Was es zeigt | Was wir daraus lernen |
|---|---|---|
| [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) (2024) | Je besser die Modelle, desto ähnlicher ihre Repräsentationen. Zwischen Bild und Sprache aber nur 0,16 von 1; für Robotik noch keine Angleichung | Vektoren eines fremden Modells passen nicht von selbst. [Patch 17](patches/rustingstrata/README.md) lehnt sie deshalb ab (Fingerabdruck der Embedding-Tabelle) |
| [Proving and Improving the PRH with JEPAs](https://arxiv.org/abs/2610.39302) (Balestriero, LeCun) | Getrennt trainierte JEPAs kommen bis auf eine Rotation zum selben Ergebnis, wenn die Paare **gute Ansichten** sind: zwei Aufnahmen derselben Szene mit unabhängigen Störungen. Ausschnitte oder Masken **einer** Aufnahme sind schlechte Ansichten: Störungen werden mitgelernt. Gilt ohne Prädiktor, also nicht für Weltmodelle mit Aktionen | Unser kleines JEPA lernte nur mit Masken einer Aufnahme. Das kann erklären, warum es [keinen Vorteil](research_notes/jepa_vla/README.md#first-run) brachte. **Nächster Versuch:** dieselbe Armstellung mit anderem Licht, Hintergrund und Kamerawinkel als Paar; am echten Roboter zwei Kameras zur selben Zeit |
| [LeJEPA](https://arxiv.org/abs/2511.08544) | SIGReg ersetzt Lehrer-Netz und Stop-Gradient. Empfohlen: Gewicht 0,05, ab 128 Beispiele pro Schritt, angewandt auf das Embedding jeder Ansicht. Der Trainings-Loss sagt die spätere Qualität gut voraus | Unser Versuch mit SIGReg war **nicht** das LeJEPA-Rezept (auf jedem Bildteil, 32 Beispiele, mit Lehrer). Dass es schadete, sagt also nichts über LeJEPA |
| [DINOv2](https://arxiv.org/abs/2304.07193) | Eingefrorene Merkmale reichen oft: ViT-S/14 erreicht 81,1 % auf ImageNet nur mit linearer Schicht, Feintuning bringt beim größten Modell etwa 2 Punkte. Gute Merkmale auch pro Bildteil. Kennt keine Sprache | Ein kleiner Kandidat für die GTX 1660, falls V-JEPA 2 (304 Mio. Parameter) zu langsam ist. Sieht nur Einzelbilder, keine Bewegung |
| [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research, Stanford, 2026) | Mittelwert abziehen, drehen, skalieren: So nutzt ein LLM einen Zustand aus der Mitte eines anderen. Im Median 40,3 % richtige Fakten über 132 Modellpaare (eigener Zustand: 56,5 %; Zufallsdrehung: höchstens 1,7 %), mit weniger als 5.000 Beispielen. Geometrische Ähnlichkeit wählt die falschen Schichten | **1.** Zwei Qwen4 mit denselben Gewichten brauchen keine Drehung. **2.** Muse und Qwen4 könnten mit so einer Drehung Vektoren austauschen; das wäre ein neuer Patch, denn unsere Vektoren gehen am Eingang hinein, nicht in der Mitte. **3.** Erst abziehen, dann anpassen: denselben Schritt brauchte unser `z_vis`. **4.** Prüfen, ob es wirkt, nicht ob es ähnlich aussieht: genau das macht `pool talk --check` |

#### Referenzen (YouTube, EN)

- [SO-101 Robot Arm: Testing 3 VLA Models and a World Model](https://www.youtube.com/watch?v=EqwGQjCfWFw)
- [How This Robot Thinks While It Moves](https://www.youtube.com/watch?v=sgh0_q-xCoQ) (`@jbhuang0604`)
- [WAMs and VLAs for Robot Learning | Cosmos Labs](https://www.youtube.com/watch?v=LagVL0KyGgo) (`@NVIDIADeveloper`)
- [Inside the World's Smartest Robot Brain [VLA]](https://www.youtube.com/watch?v=2mrGMMmrVNE) (`@WelchLabs`)

### 1. More tok/s on the GTX 1660

**Goal:** the fastest engine and settings for Qwen4 UD-IQ3_XXS, then Muse in 3 bit, on the 1660 alone and with the 2060.

Measured by gredo11dev on a GTX 1660 with 31 GiB of RAM on 27 December ([#23](https://github.com/BenediktChlopik/bun-engine/issues/23)), last row on an RTX 2060 with 15.4 GB
(not repeated here; Qwen4 UD-IQ3_XXS, 256K window):

| engine | writes, tok/s | reads, tok/s |
|---|---|---|
| Strata, our build, tuned ([#39](https://github.com/BenediktChlopik/bun-engine/issues/39)) | 33-34 | **154** (new prompt, 16K tokens). In a day's log: 146 from two pieces of a prompt on, 303 below ([#48](https://github.com/BenediktChlopik/bun-engine/issues/48), [why](#gtx-1660-server-day)) |
| Strata, ready-made (`strata setup`) | about 32-34 | about 137 |
| RustingStrata 1.9.0 ([`rusting`](#rustingstrata-the-third-engine)) | 28-32 | 343-366 (22.5K tokens; perhaps known already) |
| RustingStrata 1.9.1 with patches 01-24, tuned, **RTX 2060** ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)) | 36, 31 behind a long prompt | 275, a long prompt 416 |

**Goal: 30 tok/s writing and 300 reading. Reached on the RTX 2060 behind a long prompt. On the GTX 1660 writing is reached, and reading only if the figure of RustingStrata 1.9.0 holds for a new prompt.**
Open are the GTX 1660 with 16 GB of RAM, and a full window.

- [ ] **How busy is the real PC, and does the CPU's help pay off?** `bin/bun-engine rusting load` with `start qwen` and with `start qwen --users 4`, and reading with and without
      `--no-prefill-cpu` ([what was found without a card](#hardware-load)). If reading is not faster with the CPU, the start goes back to the card alone. Its line "CPU work" says how much of a token's time and of a
      prompt's time the CPU really computes (after `rusting build`). Nobody has measured that share on a card yet.
- [ ] **Does the pause go away when thinking leaves a chat?** `start rusting --drop-thinking` and a coding agent for a day ([patch 44](#dropped-thinking)), then `bin/bun-engine logs rusting`: how often was a chat read ahead to its end,
      how much did the next message still read, and does the reply after it write slower because other experts are on the card? Then the same day with the thinking kept.
- [ ] **Both engines on the same new prompt**, freshly started: `measure rusting --only =plain --fill 22500` and `measure qwen --only =strata --fill 22500`
      ([commands](#rustingstrata-the-third-engine)). This decides which engine to work on for reading.
- [ ] **Does a GTX 16 read long prompts faster piece by piece with Strata?** `strata run` sets it since 29 December, from a server log: 146 tok/s from two pieces of a prompt on, 303 below
      ([a day of an agent](#gtx-1660-server-day)). The switch has never run. Two starts with a new prompt of 22,500 tokens, with `m()` of [benchmarks 1.1](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december): `m pieces` and
      `m walk --set STRATA_PREFILL_LAYER_MAJOR=1`. If `pieces` does not read clearly faster, `reading()` in `scripts/strata.py` goes back. `strata tune` tries the other way by itself.
- [ ] **Strata's chat options on a card** ([what `strata run` sets](#strata-chat-cache)): after a day of the agent, does `bin/bun-engine logs --day` still show a chat going "back to" 16,896 tokens? And the test with 206,523 tokens
      again: another question behind the same text should read about 3,000 tokens instead of 9,414.
- [ ] **The same day on RustingStrata with 16 GB,** then `bin/bun-engine logs --day`: how much of the time is reading there, and how often does a chat come back changed? RustingStrata keeps up to 8 points spread evenly
      over a prompt. Keeping more of them near the end, where a program changes most, is not built.
- [ ] **llama.cpp with our patches on the same PC**, and a run over hours for stability (both announced in [#30](https://github.com/BenediktChlopik/bun-engine/issues/30)).
- [ ] **Tuning without loading the model again for each try** ([#34](https://github.com/BenediktChlopik/bun-engine/issues/34)). Both engines read their switches once, at the start, and
      keep them in constants; changing them in a running server needs a patch in each engine. Until then: `--quick`, and a stopped run goes on.

What the source shows for UD-IQ3_XXS on this card (read, not measured):

| part of the prompt | how a GTX 16 computes it | faster way to try |
|---|---|---|
| hyper-connections (Strata keeps them as BF16) | cuBLAS's plain BF16 call, though the card has no BF16 hardware. GTX 10 and RTX 20 have a faster way, a GTX 16 is in neither list | `STRATA_BF16_F32=1` (patch 09) or `STRATA_BF16_TC=1` |
| attention | tensor-core instructions, which the card does not have | patch 08, patch 07 or `STRATA_PROMPT_ATTN_OLD=1` |
| experts and the other matrices | already integer math (`dp4a`) | tile size, tokens per piece |

- [ ] **Run the prompt tuner:** `strata build` (long), then `strata tune --prompt`. It reads prompts of 8,000 tokens, shows which part takes the
      time, keeps what reads faster without writing slower, and stops at 300 tok/s (`--goal N`). Up to an hour. Then `strata check`: some of
      the settings round differently, so an answer can differ in places. Tested with a stand-in server only.

- [ ] **RustingStrata's patches on a card:** 01 to 24 are measured on an RTX 2060 ([what each gave](#rtx-2060-measured)). Open: patches 25 to 46, everything on a GTX 1660, and `--mtp 1` against the tuned settings in the
      same window without swap. `rusting tune` tries them; then drop what gives nothing. **The RTX 2060 again, with the swap emptied:** the tuner judges differently since 29 December, so two drafts, SpecFit,
      prompts layer by layer and the CPU's help can be kept where they pay ([what the last run threw out](#rtx-2060-measured)). Not built: LiteTopK, and loading experts early for CCAMoE.
- [ ] **RustingStrata on this PC** (GTX 1660, 16 GB): `rusting build`, `rusting tune`, `rusting check`, then `measure rusting --ctx 262144`. First [compare 1.9.1 with 1.9.0](#rustingstrata-the-third-engine).
- [ ] **Where the time goes:** are expert reads from RAM or the SSD the limit? `measure qwen` reports RAM, swap, loading time, what was read
      from the disks, and in its last row Strata's own clocks per phase.
- [ ] **Strata's [`--ram file`](#less-ram) against `--ram all`:** RAM in use and tok/s; `measure qwen` has both. With 16 GB, is `--ram 6` faster?
- [ ] **A full 256K window.** A prompt of 206,523 tokens is the longest so far: 22.7 minutes to read with Strata and 31 GiB of RAM ([measured](#gtx-1660-server-day); [steps](#each-card-alone-at-256k-tune-and-measure)).
- [ ] **DFlash2 against MTP drafts,** with RustingStrata: `download dflash2`, then `rusting tune` ([what is known](#rusting-dflash)). With code and with prose; stop if the extra experts eat up the gain.
- [ ] **llama.cpp with tandem.cpp's changes** (`tandem-server`, [patches](patches/llama.cpp)) against Strata: same model file and prompts. Never run on a GPU.
- [ ] **Later, only if drafting or expert reads are the limit:** SpecFit for Strata, [H-OPT](https://arxiv.org/abs/2612.35846).
      Speed factors reported in the papers come from other models and hardware and do not multiply.

#### A third engine from the best parts of both

Asked for on 27 December 2026. Chosen: **measure first, then move single parts.** A third program that links kernels from Strata and from
llama.cpp is possible in principle, but the two keep weights, experts and the chat cache in their own layouts and promise no stable interface
for single kernels, so an update of either could break it. Instead both stay whole and updatable:

- [ ] Time each phase on the 1660 in every engine: loading, reading the prompt, fetching experts (RAM, SSD, upload), expert multiplication, attention, drafting. `bin/bun-engine bench qwen --report`
      does it, in the section "Where the time goes"; llama.cpp says only how long reading and writing took.
- [ ] Where one part of the slower engine is clearly faster, port only that part to the faster one as its own patch. Keep it if the total gets
      faster and the answers stay the same.

#### Which engine `start` takes

**`start qwen` and `start muse` run on RustingStrata,** `--llama` puts them on llama.cpp, `--engine strata` puts Qwen4 on Strata. An option that RustingStrata does not know means the engine
this model had before: `--helpers` or `--kv q4_0` Strata, `start muse --fast`, `--dflash`, `--glimmer15`, `--users 2` or `CARDS=4` llama.cpp's launcher; `start` says so.

`bench qwen --report` notes the fastest engine for these cards in `runs/engines.json`, and `start qwen` names it if it is another one
([`scripts/engine_choice.py`](scripts/engine_choice.py)). It compares only what gives the same model and window: Strata, our own Strata build,
llama.cpp, llama.cpp with tandem.cpp's changes, and RustingStrata (once `rusting build` has run). For `start muse --fast`: llama.cpp or Strata on the same 3-bit file.

- What counts is one turn of an agent, 4,000 tokens read and 500 written, because an engine that writes fast but reads slowly keeps you waiting too.
- `start muse --fast` still takes the faster one of its two engines by itself.
- `start qwen --engine rusting|strata|strata-own|llama.cpp|tandem` decides by hand.
- The pool always uses the engine its file names, RustingStrata for a new model; `start pool --llama` is the exception for one start.

### 2. One binary, few commands

Asked for on 27 December 2026: all programs merged into one binary, and much fewer commands. Step 2 is built; the one binary is not. It is written for the GTX 1660
PC of [AGENTS.md](AGENTS.md). Today there are 39 command words (52 commands with their subcommands), about 11,000 lines of Python, three build shells and
seven engines.

#### Commands: 7 instead of 39

```bash
bun-engine status               # also plain "bun-engine": what runs, what is installed, what limits this PC
bun-engine get [MODEL]          # download and prepare (asks first, checks the checksum); without MODEL: the list
bun-engine start [MODEL...]     # API and web page on http://127.0.0.1:8080; without MODEL: only the web page
bun-engine stop [MODEL...]      # without MODEL: everything
bun-engine logs [MODEL] [-f]
bun-engine bench [MODEL]        # tok/s; --report: all measuring steps; --tune: keep the fastest settings
bun-engine pool ...             # hardware pools: which model gets which cards, memory, cores and boards
```

All seven exist today on top of the Python tool.

**`pool`** takes over all of the hardware pool management (today `pool` and `model`, `scripts/pools.py`, `runs/pools.json`):

```bash
bun-engine pool                       # what is loaded where: cards, VRAM, CPU cores, boards
bun-engine pool plan [FILE]           # only show what would fit
bun-engine pool add MODEL             # choose with --card, --vram, --cores, --board, else picked for you
bun-engine pool load|unload MODEL
bun-engine pool swap OLD NEW          # free the memory first, then load
bun-engine pool remove MODEL
bun-engine pool mode|reload           # as today
```

`MODEL` is `qwen`, `muse`, `embed`, `speak`, `aitherzeal` or the path of a GGUF file. The engine follows from the model and the cards, and `status` says
which one was picked. Options of `start`: `--ctx`, `--port`, `--fast`, `--gpu`, `--foreground`, `--dry-run`, and the engine's own after `--`. Rarer:
`--users`, `--keys`, `--lora`, `--lookup`, `--lend`.

| Today | Then |
|---|---|
| `strata`, `muse`, `run`, `cluster`, `ternary`, `embed`, `speak`, `fpga`, `serve`, `dual` | `start MODEL` |
| `web` | part of `start` |
| `pool`, `model` and their subcommands | `pool` |
| `users`, `worker` | `start --keys FILE`, `start --lend ADDRESS` |
| `download`, `split-model`, `pack`, the `setup` steps | `get` |
| `build`, `build-fast`, `build-glimmer15`, `build-host`, the `build` steps | gone: the binary is built once |
| `update` | git, see [below](#engines-stay-updatable-with-git) |
| `bench`, `measure`, `tune`, `cpu-speed`, `strata tune`, `strata check` | `bench` |
| `hardware`, `check`, `layers` | `status` |
| `lora on`, `lora off` | `start --lora FILE` |
| `lora` data and training, `trunk4`, `board` | development scripts, no command |

#### The binary

One executable from one `nix build` that starts no second program.

| Program today | In the binary |
|---|---|
| the Python command line `bin/bun-engine` | a small program of ours with the 7 commands and the web page |
| `llama-server`, `tandem-server`, `llama-fit-params`, `llama-quantize`, `ggml-rpc-server` | our one llama.cpp, linked in |
| the Strata engine and its Python server | the engine linked in; the server: decision A |
| the FPGA plugin and the programs from `third_party/tritfabric/host/` | linked in, behind `start`, `get` and `bench` |
| NeuTTS Mini 1, a Python package | through its C interface (not checked) |
| tests and benchmarks | stay separate |

Outside stay NVIDIA's driver and run-time compiler, and the models.

**Same names twice.** Two engines in one program can collide. A way around it: compile with `-fno-gnu-unique`, join each with
`ld -r --force-group-allocation`, hide all but its entry with `objcopy --keep-global-symbol`. Tried with a toy pair only, **not with CUDA code.**

#### Engines stay updatable with git

Done on 27 December 2026. Each engine is a submodule in `third_party/`, pinned to one commit; our changes are patch files in `patches/<engine>/`
and are applied to a copy by every build.

| Engine | Git source | Our changes |
|---|---|---|
| llama.cpp | `ggml-org/llama.cpp` | `patches/llama.cpp` |
| Strata | `Niko1221/Strata` | `patches/strata` |
| TritFabric | `flufy3d/TritFabric` | `patches/tritfabric` |
| Bantam (launcher and download only) | `BenediktChlopik/bantam` | none; its engine changes are in `patches/llama.cpp` |

`scripts/update_engine.py NAME` moves an engine to a newer version, builds and tests, and changes nothing if a patch no longer fits. A GitHub job
does the same every day and opens a pull request; `main` changes only when you merge it. The tests run on tiny models **without a GPU**, so try a
new version on the card before merging. The planned flake has to set `inputs.self.submodules = true`.

#### To decide

- **A. Strata's server** is Python. Put a Python interpreter into the binary (small work, updates stay easy; recommended) or rewrite it (large, and
  every update must be ported).
- **B. Muse engine:** RustingStrata is the standard since 29 December 2026; llama.cpp (`--llama`) and Strata (`muse --strata`) are there too. Measure all three.
- **C. FPGA and AitherZeal code.** The target PC has no board and AitherZeal needs 32 GB: leaving it out makes the work much smaller.

#### Steps

- [ ] **0. Measure** (section 1).
- [ ] **2. What the short commands still lack:** the web page is on port 8090 (`start` without MODEL), two chat models at once answer on the pool's port, and `--fast` means
      something else for Muse than for Qwen4.
- [ ] **5. The binary** (large): the 7 commands, the web page inside; what is not ported yet still calls the scripts. That Strata and llama.cpp fit into one program is shown
      ([`scripts/link_test.py`](scripts/link_test.py): 203 MB, no name collides, not run on a GPU); RustingStrata was not part of that test.
- [ ] **6. Link the rest in** (large), delete the Python command line and the old build steps, update the docs.

**Done when** `nix build` on the target PC gives one file and `bun-engine get qwen && bun-engine start qwen` answers with no second program.

### 3. Qwen4 with Strata, for coding

Strata is the second way since RustingStrata became the standard (`start qwen --engine strata`, [steps](#7a-nvidia-gpus-with-strata-recommended-for-gpus)). It has not run on this PC.

- [ ] `strata setup`, `strata run`, `strata tune`, then `bin/bun-engine measure qwen` (also behind a long prompt and 2 requests at once) and send
      back `runs/measure/qwen.md`. Two at once mainly shortens waiting: on a similar model and a 12 GB card others got little more total speed than
      one at a time with drafts (0.99-1.15x, [source](https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md)).
- [ ] `strata lookup build`, then `strata lookup replay` on your own sessions and `measure qwen --lookup /your/project`.
- [ ] Swapping on the real card: both models in the pool ([commands](#add-load-unload-and-swap-models-while-the-pool-runs)),
      `bin/bun-engine pool switch` in both directions and the same from `bin/bun-engine web`. Is the video memory free in time, and does the engine end with
      everything it started? Only tried with stand-ins and a tiny model.

Strata forks, on an RTX 3060 ([how](#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060)):

- [ ] `strata tune --own`: are the fork kernels faster, and the answers the same?
- [ ] First run of `muse --glimmer15`: does 256K fit, how fast is it?

### 4. LuckySpec: expert pruning in Strata

**Goal:** faster coding and agent work, by loading fewer experts while Strata checks drafted tokens. Small changes in the output are accepted, so it is
**opt-in and off by default**.

**In RustingStrata it is built** (patch 07, `STRATA_COPRUNE=1`) and brought no gain on an RTX 2060 ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)). What follows is only for Strata, where the
[tools to measure](research_notes/luckyspec/README.md) are built and the engine is unchanged.

**Source:** [LuckySpec](https://arxiv.org/abs/2612.19204). Its authors report +5.9-12.3 % decode on Qwen4-35B-A3B in Strata with about 43 % fewer distinct experts per check,
and accuracy close to unpruned (HumanEval 89.0 against 90.2 %, GSM8K 96 against 97 %). They used a 24 GB L4, the Q4_K_M file and a distilled draft model. Here many
experts of UD-IQ3_XXS are computed on the CPU or uploaded, so the gain can be larger, smaller or none. For that case the paper has a variant that weighs whether
an expert is already in VRAM (CoPrune-Cost).

- [ ] **2. Baseline** with the tuned settings and our own build: `bench --runs 5 --json`, plus a fixed set of our own coding tasks. Note tok/s, accepted drafts and distinct experts per check.
- [ ] **3. Count first.** `analyze.py summary` on Strata's route dump, `analyze.py prune` on a llama.cpp trace with router weights (Strata writes none for checks).
      **Goal:** see how many distinct experts pruning could remove beyond Strata's own skip. Stop if it is few.
- [ ] **4. CoPrune as a switch,** off by default: per check window, skip the experts that matter least, before their weights are loaded. Kept as a patch against the pinned commit.
      It must first hand the router weights of a check to the host. The authors' Strata patch (for an L4) is the place to look.
- [ ] **5. Compare** on and off: speed, coding tasks, `benchmarks/run_quality_bench.py` if it can talk to the Strata server.
- [ ] **6. Optional:** the CoPrune-Cost variant, then the paper's guard (DriftGuard) if answers get worse.

**Keep it if** decode is at least 5 % faster on our own coding tasks and no task that passed before fails. Otherwise drop it and try
[LibraSpec](https://arxiv.org/abs/2608.08721).

**The authors' code** is public: [larryllr/LuckySpec](https://github.com/larryllr/LuckySpec). Not tried on our pin or our cards.

### 5. Coding LoRA (issue #2)

The [tools](docs/lora.md) are built and tested with a tiny model. No training on the FABLE-5 traces, which are Claude outputs.

- [ ] Run the [steps](docs/lora.md#the-ready-made-coding-adapter-issue-2) for the
      [DeepSeek-distilled adapter](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-DeepSeek-V4.1-Flash-Coding-Distilled-GGUF) on the GPU:
      does `lora check` accept it with the real files, does it answer better, and how much of it survives the rounding into UD-IQ3_XXS?

### 6. Embeddings

Low priority; [issue #1](https://github.com/BenediktChlopik/bun-engine/issues/1) is closed as not planned. The FPGA route needs an AMD card
([Brainsmith](research_notes/brainsmith/README.md)), so this is GPU or CPU work.

- [ ] `bin/bun-engine download embed`, then `bin/bun-engine embed` ([steps](#embeddings-for-search-in-your-own-files)) serves
      Qwen3-Embedding-0.6B. Tried with a small stand-in model only: run it with the real one.
- [ ] Search by meaning and a memory for the coding agent on top of it: an index of the project and a tool the agent can call beside `grep` ([why](#better-work-from-the-model-what-embeddings-bring-and-what-jepa-does-not)).
      First measure whether answers get better and how many tokens of reading it saves.

### 7. Speech

The [server](#speech-text-to-speech) for NeuTTS Mini 1 is built and tested with stand-ins ([issue #19](https://github.com/BenediktChlopik/bun-engine/issues/19)).
It has not run with the model.

- [ ] Accept the model's terms, read its licence, `speak setup`, `download neutts`, `bun-engine start speak` on the PC (NixOS): does German sound right?
- [ ] `speak measure`: time to the first audio, speed, memory. Then `bench` alone and during `speak measure --repeat 20`: what does it cost the chat model?

### 8. StepJEPA

**Question:** does StepJEPA (latent step-by-step reasoning with a JEPA transition loss, arXiv 2611.40377) beat chain-of-thought (CoT) on a dense 30B model?
Feasibility and effect only, no engine integration.

**So far:** a prototype on a small model of our own, with its own toy tasks. With [three seeds](research_notes/stepjepa/README.md#three-seeds) StepJEPA
did no better than answering directly (28-30 % right at the trained depths), and chain-of-thought is far ahead (90-100 %). **These runs had a fault of ours;** repaired, one seed
reaches 100 / 80 / 42 % with 1 / 2 / 3 steps ([numbers](research_notes/stepjepa/README.md#29-december-a-fault-found)). The JEPA loss helped in two of three seeds. No sign of an advantage. The paper's results come from models of 19M to 164M parameters.

- [ ] The repaired prototype with three seeds against its controls: `bin/bun-engine rusting tune --jepa` (hours, on the CPU; also the last step of `rusting tune`).
- [ ] What [issue #4](https://github.com/BenediktChlopik/bun-engine/issues/4) asked for: the comparison with MiniCPM5-1B as the base (`stepjepa.py compare --backbone openbmb/MiniCPM5-1B`,
      needs peft and a GPU). Never run, although the issue is closed as completed.
- [ ] Ask the authors for code and weights, check the licence.

**Only if** StepJEPA comes close to CoT at the trained depths, go on to Muse (`muse-q4k`, the ternary files answer worse):

- [ ] Baselines: CoT at a fixed token budget, and answering directly. Accuracy, tokens per answer, latency, tok/s.
- [ ] An adapter (under 1 % more parameters) on attention and FFN projections, base weights frozen, trained on a rented GPU. Learning rate, batch size and
      step count are fixed before. Stop if the validation loss does not fall.
- [ ] Evaluate on a test set never used for tuning (ProntoQA first, then a GSM8K subset), 3 seeds or confidence intervals, with the ablation. Results go to `reports/`.

**Promising only if** it matches CoT's accuracy with clearly fewer tokens, or beats it at the same budget, with confidence intervals.

**Risks:** the effect may vanish or reverse at 30B; without the authors' code, a fault of the prototype cannot be told apart from a fault of the idea;
Muse Q4_K is not checked on this kind of task.

### 9. Muse ternary hybrid on the RTX 3060

The file that leads (11.7 GB, `download muse`, `CARDS=0`, [steps](#muse-ternary-on-one-rtx-3060-12-gb-the-main-path-for-muse)). By llama.cpp's
estimate, with 11,900 MiB free it sits on the card whole up to a 196,608 context; at 256K 3 layers run from RAM, which is accepted (8 layers with
11,300 MiB free, as with a desktop on the card). At 16K it needs 11,125 MiB free to sit on the card whole.

- [ ] **First run:** check the free memory (`nvidia-smi --query-gpu=memory.free --format=csv`), `download muse`, `muse --ctx 16384 --dry-run`
      (expect 0 layers on the CPU), then `muse --ctx 16384` (or `bin/bun-engine start muse --llama --ctx 16384`, in the background). Are the answers usable?
- [ ] **Measure:** `bin/bun-engine measure muse`, then send back `runs/measure/muse.md`. It runs 16K to 256K, at 256K with and without
      [`--kv-host`](docs/muse.md#--kv-host-the-big-part-of-the-kv-cache-in-ram) (every layer then stays on the card, but the CPU computes the full
      attention; the run that issue #5 asked for), and keeps three sample answers.
- [ ] **Compare with 3-bit and with drafting from files:** `download muse-fast` and `download muse-iq3` first, then `measure muse` also covers
      [`--fast`](docs/muse.md#--fast-drafting-with-a-small-model), without the draft model, other `DFLASH_N`,
      [`--draft-alpha`](docs/muse.md#--draft-alpha-draft-length-by-confidence) and IQ3_XXS with and without `--no-ngram`. Add `--lookup /your/project`
      for [drafts from files](docs/muse.md#--lookup-drafts-from-files-and-earlier-requests).

### 10. Muse through Strata

**The question changed on 29 December 2026:** Muse's standard engine is now RustingStrata ([limits](#rusting-muse)), with llama.cpp behind `--llama`. Strata is worth it only if it beats both.
`strata setup --muse` and `muse --strata` are there ([docs](docs/muse.md#muse-on-strata)); nothing of it has run on a card.

- The engine is ready-made (`strata-glimmer` 0.1.94, CUDA 12 and 13). By Strata's estimate a 12 GB card with 16 GB of RAM runs it, with part of the
  file in RAM.
- It reads the IQ3_XXS file of `download muse-fast` and Meta's Q4_K, **not the ternary files**. So the ternary hybrid stays on the other two.
- Drafting from files (`--lookup`) is llama.cpp's only.

- [ ] **Compare on the card:** `strata setup --muse`, then `measure muse`: "3-bit in Strata" beside llama.cpp's 3-bit rows, tok/s and the three
      answers. Then decide the path for the 3-bit file.

### 11. A 100B+ model on three cards

**Goal: a model with 100 billion parameters or more (DeepSeek, Qwen, GLM or Kimi) on the RTX 3060, the RTX 2060 and the GTX 1660 together, with a
window of at least 256K tokens and 2 connections at once** ([issue #13](https://github.com/BenediktChlopik/bun-engine/issues/13)). Nothing of it has been tried.

**Strata itself has little for this:** the pinned version runs no DeepSeek model. [Abyss](https://github.com/zephel01/Abyss) (MIT, descended from
Strata through Project Maya) is what to try first.

**Candidates, from the Abyss README (26 December 2026), not checked here:**

| Model | File | Built for (GPU / RAM) |
|---|---|---|
| Qwen3.5-122B-A10B, IQ3_XXS | 51.4 GB | 16 / 64 GB |
| DeepSeek V4 Flash 0731, IQ1_S | 61.7 GB | 16 / 64 GB |
| Qwen3.8-Flash-Next, IQ2_M (parameter count to check) | 67.5 GB | 12 / 32 GB |
| GLM-5.3-Flash, IQ2_XS (parameter count to check) | 94.1 GB | 32 / 96 GB |

No Kimi model is listed there.

**Known limits:**

- Every file is larger than the 40 GB of the three cards (24 GB) and the RAM (16 GB) together, so experts are read from the SSD: expect it to be slow.
- Two connections need a second KV cache and share the SSD.
- About 60 GB of the SSD are free: only the Qwen3.5-122B file would fit, with little to spare.
- The RTX 2060 and GTX 1660 are not named there as measured.

Steps:

- [ ] **Read first:** does Abyss build for sm_75 (RTX 2060, GTX 1660), split over three unlike cards (`--gpus`), reach 256K and serve 2 requests at once?
      Read in part on 26 December 2026 (its source at `4709591`, nothing built): ready-made binaries cover RTX 30-50, an RTX 20 compiles from source with
      CUDA 13; its tests are on an RTX 5090 and 3090. `--gpus` splits the layers and stays on one card where that is faster. Several requests at once exist only
      for Inkling 2 Mini with every expert in VRAM, so a second connection to the 122B would wait. Still open: the GTX 1660 (no tensor cores) and 256K.
- [ ] **Calculate:** video memory and RAM for 256K with 2 connections, per candidate (q4 KV cache).
- [ ] **Kimi:** find an engine and a file that fit, or drop it.
- [ ] **Space:** make room on the NVMe SSD; ask before downloading.
- [ ] **RTX 3060 alone:** start with Qwen3.5-122B and a short window: tok/s and whether the answers are usable.
- [ ] **All three cards:** 64K, 128K, 256K, with 1 and 2 connections. Keep a card only if it makes it faster.
- [ ] **Decide:** keep it in Abyss, port to our pinned Strata (large job), or drop it if it stays too slow on 16 GB of RAM.

### Built, never run for real

On `main`, without a step above. None of this has run with the real files on a GPU.

- [ ] **Pictures with Qwen4 on RustingStrata** ([how](#rusting-vision)): does a real photo get a right answer on the GTX 1660, and how long does it take? Then: MTP drafts also in a chat
      with a picture. RustingStrata's [pull request 454](https://github.com/RustingStudio/RustingStrata/pull/454) does that behind a switch; 1.9.1 does not have it.
- [ ] **Muse on RustingStrata,** its standard engine ([how, and its limits](#rusting-muse)): does it answer, and how fast against `--llama`?
- [ ] **Muse image input:** `muse --mmproj FILE` is not tested.
- [ ] **Muse with several users:** `muse --users N` was checked with a tiny model and simulated boards only ([docs](docs/muse.md#several-users)).
- [ ] **Muse with Meta's draft file:** `download muse-dflash`, then `muse --dflash`. Drafting with a plain DFlash file was fixed (`73db222`), but
      not checked with this one.
- [ ] **An adapter of our own:** `lora prepare` and `lora train` ([docs](docs/lora.md)) were tried with a tiny model; no adapter has been trained.
      Never on the FABLE-5 traces.
- [ ] **Other ternary models:** `bin/bun-engine ternary` ([docs](docs/ternary.md)) is not tested with a released model, the CUDA kernels or a real
      download.
- [ ] **Docker images** ([steps](#11-docker-linux-host-only)): written, never built. They hold `third_party/tritfabric/host/`, the AitherZeal path, which
      needs more RAM than this PC has.
- [ ] **GPU backend of `third_party/tritfabric/host/`** (`BUN_ENGINE_CUDA=ON`, [docs](docs/gpu-pool.md)): compiles and links since 27 December 2026
      (nvcc 13.0, sm_75, after three small fixes); never run on a card. AitherZeal only, too.

### From the issues

The issues up to #39 were closed on 27 and 28 December 2026, after their content was moved into this README; #42 to #46 followed on 29 December; #48 is open. **Closed does not mean done:** the open steps are
listed here and in the sections named. Issues with nothing left to do are deleted from this table (#28, #32, #33, #42). Speed figures from the issues are estimates or were reported by others; none was measured by us.
Ask before downloading models.

| Issue | About | Now in this README | Still open |
|---|---|---|---|
| [#2](https://github.com/BenediktChlopik/bun-engine/issues/2) | ready-made coding LoRA for Qwen4 | [plan 5](#5-coding-lora-issue-2), [docs/lora.md](docs/lora.md) | every step with the real adapter and a GPU |
| [#5](https://github.com/BenediktChlopik/bun-engine/issues/5) | Muse IQ3_XXS on NixOS and one RTX 3060 (gredo11dev) | [measurement](#12-muse-glimmer-30b-on-an-rtx-3060-25-december), [other reports](#5-other-reports), [plan 9](#9-muse-ternary-hybrid-on-the-rtx-3060), [docs/muse.md](docs/muse.md) | a run on a 3060 or on NixOS after the fixes |
| [#11](https://github.com/BenediktChlopik/bun-engine/issues/11) | faster engines for an RTX 3060 | [forks for one RTX 3060](#worth-a-test-on-one-rtx-3060) | Betelgeuse not tried; `muse --glimmer15` never run |
| [#13](https://github.com/BenediktChlopik/bun-engine/issues/13) | a 100B+ model on three cards | [plan 11](#11-a-100b-model-on-three-cards) | everything; which cards it is for must be confirmed |
| [#16](https://github.com/BenediktChlopik/bun-engine/issues/16) | Qwen4 at 256K on a 6 GB card | [steps per card](#each-card-alone-at-256k-tune-and-measure), [GTX 1660](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december), [RTX 2060](#rtx-2060-measured) | a full window; the GTX 1660 with 16 GB |
| [#18](https://github.com/BenediktChlopik/bun-engine/issues/18) | ACE Music v1 Flash | below | everything; does not fit the target PC |
| [#19](https://github.com/BenediktChlopik/bun-engine/issues/19) | NeuTTS Mini 1, text to speech | [guide](#speech-text-to-speech), [plan 7](#7-speech) | a run with the model, NixOS, `speak measure` |
| [#21](https://github.com/BenediktChlopik/bun-engine/issues/21) | more tok/s on the GTX 1660 | [plan 1](#1-more-toks-on-the-gtx-1660) | reading new prompts; 16 GB of RAM |
| [#23](https://github.com/BenediktChlopik/bun-engine/issues/23) | Qwen4 measured on a GTX 1660 (gredo11dev) | [benchmarks 1.1](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) | a full 256K prompt |
| [#26](https://github.com/BenediktChlopik/bun-engine/issues/26) | Docker: zombies and `/run/user/0` (gredo11dev) | [Docker](#11-docker-linux-host-only), [troubleshooting](#9-troubleshooting) | `enable-linger` on Unraid; our images have no init of their own |
| [#27](https://github.com/BenediktChlopik/bun-engine/issues/27) | JEPA instead of or beside chain-of-thought between models (gredo11dev) | [plan 0](#0-knowledge-handoff-jepa-embeddings--a2a-für-robotik--vla), [plan 8](#8-stepjepa) | an idea for later, nothing built |
| [#30](https://github.com/BenediktChlopik/bun-engine/issues/30) | every row of `strata tune --own` on a GTX 1660 (gredo11dev) | [benchmarks 1.1](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) | llama.cpp on that PC, a run over hours (190K tokens came with #48) |
| [#31](https://github.com/BenediktChlopik/bun-engine/issues/31) | reading prompts: 153 against 366 tok/s (gredo11dev) | [the window on a 6 GB card](#each-card-alone-at-256k-tune-and-measure), [benchmarks 1.1](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) | **not solved:** new long prompts are read at about 150 tok/s ([plan 1](#1-more-toks-on-the-gtx-1660)) |
| [#34](https://github.com/BenediktChlopik/bun-engine/issues/34) | `tune` takes hours (gredo11dev) | [tuning](#7a-nvidia-gpus-with-strata-recommended-for-gpus) | the model is still loaded again for every try ([plan 1](#1-more-toks-on-the-gtx-1660)) |
| [#39](https://github.com/BenediktChlopik/bun-engine/issues/39) | the whole `tune` table, the running server, reading with and without a cache (gredo11dev) | [benchmarks 1.1](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december), [`rusting tune`](#rustingstrata-the-third-engine) | a run over hours (the rest came with #48) |
| [#43](https://github.com/BenediktChlopik/bun-engine/issues/43) | Strata's count stands still while reading (gredo11dev) | [troubleshooting](#9-troubleshooting) | reading itself is as slow as before on a GTX 1660 |
| [#45](https://github.com/BenediktChlopik/bun-engine/issues/45) | RustingStrata tuned and measured on an RTX 2060 (gredo11dev) | [benchmarks 1.1b](#rtx-2060-measured) | tuned against one draft in the same window, without swap; patches 25 to 37 |
| [#46](https://github.com/BenediktChlopik/bun-engine/issues/46) | `Q4_HOST=0.0.0.0` answered 403 in the LAN (gredo11dev) | [RustingStrata](#rustingstrata-the-third-engine) | a try from a second PC |
| [#48](https://github.com/BenediktChlopik/bun-engine/issues/48) | every log of three PCs, 27 to 29 December (gredo11dev; open) | [a day of an agent on the GTX 1660](#gtx-1660-server-day), [single tries on the RTX 2060](#rtx-2060-measured), [what `strata run` sets since](#strata-chat-cache) | the new settings on a card; the same day on RustingStrata with 16 GB ([plan 1](#1-more-toks-on-the-gtx-1660)). On the NixOS PC the build stopped behind llama.cpp with `Could NOT find Threads`: not looked into |

**256K on a 6 GB card** (#16): Qwen4 UD-IQ3_XXS through the pinned Strata, each card on its own, 16 GB RAM. Estimates assuming enough RAM
(new chat / full window): GTX 1660 34-48 / 30-43 tok/s, code 42-60 / 37-54; RTX 2060 43-62 / 39-55, code 54-77 / 48-69. No fork for these
cards was found.

- [ ] Muse (#17) on llama.cpp: `muse --ctx 262144 --dry-run`; does it load within 16 GB of RAM? With and without `--kv-host`.

**Music: ACE Music v1 Flash** (#18), songs from a text description and optional lyrics. Nothing tried. From its
[model card](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash): up to 10 minutes of 48 kHz stereo; its own program `acemusic` (web page,
command line, HTTP API), on NVIDIA through vLLM, not Strata or llama.cpp; from 8 GB of video memory, about 13 GB of disk; code Apache-2.0,
weights under its own community licence.

- **It does not fit the target PC:** the GTX 1660 and RTX 2060 have 6 GB. On an RTX 3060 the INT8 variant would fit (download about 9.3 GB,
  3.1 GB more for the optional draft model). The card gives no speed for a 3060 and no RAM need.
- [ ] Only with a 12 GB card: read licence and install script, install a pinned release (do not pipe the installer into a shell), try
      `acemusic` with vLLM on NixOS, measure, add it to `bin/bun-engine` on 127.0.0.1. Only one model fits the card, so switch between music
      and chat.

### FPGA boards (optional)

- [ ] **Muse ternary on the boards:** today they take only Q4_K layers. The repacking from TQ1_0 to the boards' PTQ1_0 loses nothing
      (`tq1_repack.hpp`, `test_tq1_repack`: every weight equal, 3.7 % more bytes). Open: `dense_ffn.cpp`, the CPU's share and `muse.py` for this format.
- [ ] `bin/bun-engine cpu-speed`: how much the CPU can take over from the boards.
- [ ] One real board (`board pack`, `board tune`, `bench`), then several.
- [ ] How much the two `dual` servers slow each other (`bench --with`).

#### More tok/s

| Upgrade | tok/s now -> possible | State |
|---|---|---|
| [New core](#new-fpga-core-the-whole-model-on-the-boards) | see below | in work |
| llama.cpp: all ten kernel fusions ([why](docs/gpu-launches.md)) | 36-42 -> at best 39-53; slower than Strata | idea |

#### Several users: what could be done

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

- [ ] **Four user slots in the new core**, designed in from the start. More users add little; 4 boards alone hold about 6 at 16K.
  [Design](docs/new-fpga-core.md#several-users); the linear attention takes several users (simulated), the rest comes with the sequencer.

#### Other ideas for the boards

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

#### New FPGA core: the whole model on the boards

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

One step of 8 tokens, ms (`benchmarks/estimate_newcore.py`):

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

The [speed model and design](docs/new-fpga-core.md) exist and most blocks are simulated. Open steps (the numbers are referred to elsewhere):

- [ ] **0. Compare first:** `bin/bun-engine strata run`, then `bin/bun-engine bench`. If that is already fast enough, stop here
  ([how](#before-the-new-fpga-core-three-measurements)).
- [ ] **2. Probe bitstream** for one board: 8 tokens per pass over the weights. **Goal:** at least 30 GB/s with IQ3_XXS. Built and simulated (all formats bit-exact, 37 GB/s
  at 200 MHz); left: a Quartus build and a board.
- [ ] **3. Board-to-board exchange** without the CPU in between. **Goal:** below 10 us. The test works with today's bitstream and two boards:
  `build-linux/nc_probe --p2p`.
- [ ] **4. The missing blocks** in simulation, each checked against a reference:
  - [ ] sparse attention, sequencer with its compiler and the weight packer, second PCIe window in the shell
- [ ] **5. GPU program for the most used experts**, a kernel that stays on the GPU. **Gain (estimate):** code 82-101 → 112-146 tok/s with 4 boards.
- [ ] **6. One whole layer** in simulation, same numbers as the reference.
- [ ] **7. All 40 layers** on one board, then 2 to 4 boards.
- [ ] **8. Quality:** weights outside the experts at 4 bits instead of 6 and 8. **Gain (estimate):** code 82-101 → 93-117 tok/s; loss unknown.
  `bin/bun-engine trunk4` makes that model file; how much weaker it answers needs your GPUs.

Go on after 2 and 3 only if both goals are met. They need Quartus Prime Pro (paid) and a real board.

All 100 work packages: [docs/agent-tasks.md](docs/agent-tasks.md).

That file tracks no status. A check against the code on 26 December 2026 found these still open (not every package was checked):

- [ ] Every **[HW]** and **[Q]** package: nothing in this fork was measured on a card or board, and the new core has had no Quartus run.
- [ ] 001: run the commands of [docs/benchmarking.md](docs/benchmarking.md) on the PC; none has been run.
- [ ] 018: record router traces on the real model and see what `benchmarks/expert_groups.py` saves ([how](docs/bantam.md#router-traces-and-the-cache-simulator)).
- [ ] 036 and 096: `tune` with `--miss-share`, and the stop on a hot or failing board, on a real board.
- [ ] 045-051: no fusion kernel in `patches/`.

### Speed details

**llama.cpp** (needed for boards in the same chat). New chat / window nearly full.

| GPU | No FPGA | With FPGA |
|---|---:|---:|
| **2060 + 1660, newer engine, `--mtp`** | **37-47** / 30-38 | 45-57 / 35-45 † |
| ↳ writing code | **41-47** / 34-38 | 50-57 / 39-45 † |
| 2060 + 1660, newer engine | 35-39 / 28-31 | - |
| 2060 + 1660, Bantam's engine, `--mtp` | 35-41 / 29-34 | 39-46 / 31-38 |
| ↳ writing code | 39-41 / 32-34 | 43-46 / 35-38 |
| RTX 2060 or 1660 SUPER | 24-25 / 20-21 | 1: 24-27 / 20-23, 3: 26-29 / 22-24 |
| RTX 3060 12 GB alone | not estimated (Strata: 54-77, [README](#-speed)) | not estimated |
| GTX 1660 | 21-22 / 18-19 | 1: 22-24 / 19-21, 3: 23-25 / 20-22 |
| ↳ writing code, `--mtp` ‡ | 23-24 / 20-22 | 1: 25-27 / 22-24, 3: 26-28 / 23-25 |

‡ Estimate with drafting for code (1.93 tokens a step, a step costs 1.45 times as much); with boards, the same gain as without
(1.12-1.15 times) is assumed. Nobody has measured it.

**AitherZeal** (ternary, weaker answers, made for the FPGAs)

| GPU | 1 FPGA | 2 FPGAs | 3 FPGAs |
|---|---:|---:|---:|
| RTX 2060 / 1660 SUPER | 30-34 / 24-27 | 29-33 / 24-27 | 30-34 / 24-28 |
| RTX 3060 12 GB alone | not estimated | not estimated | not estimated |
| GTX 1660 | 26-30 / 22-25 | 25-28 / 21-24 | 26-29 / 22-24 |
| None, the whole CPU helps (i7-5820K to 1.3 x as fast) | 21-25 | 24-28 | 27-30 |

One board is as fast as two with a GPU, because the CPU computes four of the eight experts meanwhile. Without a GPU, 2 and 3 boards are slower than stated here before
([why](docs/multicard.md#speed-estimate)).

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
How the llama.cpp estimates are calculated: `benchmarks/estimate_tps.py`.

</details>

### Tests

With random-weight models of the real shape, simulated boards and CPU processes as GPUs, the output matches plain llama.cpp or the original engine
(all tokens, or up to a near tie). `build-fast` compiles on the target PC; Strata has run on a user's GTX 1660 only.
**Not tested by us:** running on CUDA, real boards, accepted `--mtp` guesses, a real network.

```bash
for t in binaries diet tune users bench measure rusting rusting_cluster qwen4_files rusting_kernels read_ahead load server_day embed spec_matrix cache_sim dual strata lookup board luckyspec muse_plan pools share cli lora stepjepa jepa_vla talk speak glimmer15 hardware expert_groups; do python3 tests/bantam/${t}_check.py; done   # no model, GPU or board
python3 tests/engines_check.py && python3 tests/update_engine_check.py   # submodules, patches, the update script
python3 tests/standin_cuda/run.py plan runs/rusting/target/release/rustingstrata -- --chunk dynamic --kv q8 --kv-host all --mtp 1   # RustingStrata's memory plan for 6 GB without a card (clang, numpy)
python3 tests/standin_cuda/run.py test BINARY qwen4   # one model on two PCs (patches 29, 35, 36) against two cards in one PC, about an hour. BINARY: the line "Executable tests/rpc.rs" of "cargo test --test rpc --no-run" in third_party/rustingstrata
python3 tests/bantam/muse_draft_check.py --bin /path/llama.cpp/build/bin --work /tmp/muse-draft   # muse --draft-alpha and --lookup, tiny models (build-fast engine, numpy)
python3 tests/bantam/iq3_kernel_check.py   # the faster IQ3 kernel against llama.cpp's own (needs the llama.cpp sources of build-fast)
python3 tests/bantam/lora_check.py --llama /path/llama.cpp   # the whole LoRA chain with a tiny model: needs a built llama.cpp, torch, transformers, peft, trl
```

</details>

## 🆕 Updates

<details>
<summary><b>What changed, newest first</b></summary>

Newest first: highlights per day, and every commit of this repository in the fold-outs, main features in bold (up to `d5a1be8`, newer ones in the [commit history](https://github.com/BenediktChlopik/bun-engine/commits/main)). Speeds are estimates unless marked measured; the line "not measured" means no commit ran it on a GPU.

### 2026-12-29

- **[Chats without an end](#chats-without-an-end):** `start diet` is a server in front of any model that sends only the passages of a long chat that fit the question, found by the embedding model; they always fill a fixed share of the budget, and model
  and database can be on another PC (`--on me@laptop`). `start rusting --endless` (patch 47), or `cluster --rusting me@laptop --endless`, lets a chat outgrow its window. Tried with stand-ins and on a simulated card only. After the update: `rusting build`.
- **[Pictures with Qwen4 on two PCs](#pictures-on-two-pcs)** (patch 48): `cluster --rusting` takes photos and screenshots once the image reader is on the laptop. Simulated card only.
- **What embeddings and JEPA can do for better answers** ([overview with sources](#better-work-from-the-model-what-embeddings-bring-and-what-jepa-does-not)): search by meaning is the most promising, JEPA losses the least. Also written down: `rusting tune`
  looks at speed only, not at RAM, swap or power. Documentation only.
- **No pause of minutes when earlier thinking leaves a chat** ([what happens and what helps](#dropped-thinking), RustingStrata [patch 44](RUSTING_PATCHES.md), set by `rusting run` for Qwen4): the engine keeps the state behind your last message and
  reads the shorter chat while you read the answer. New: `start rusting --drop-thinking`, which saves the window. With the default nothing changes: the thinking stays and is not read again. **Run on a simulated card only.** After the update: `rusting build`.
- **Research: thinking that leaves a chat** ([report, in German](<reports/Erhaltenes Denken ohne Neulesen.md>)): papers and code of other engines, and the likely cause of the long pauses in [issue #48](#gtx-1660-server-day).
- **Thinking in vectors (StepJEPA): a fault of ours found,** and the comparison is now the last step of `rusting tune` (alone: `rusting tune --jepa`). Repaired and from a model that already reasons in writing, it solves 100 / 80 / 42 % of
  tasks with 1 / 2 / 3 steps instead of 32 / 26 / 29 % ([numbers](research_notes/stepjepa/README.md#29-december-a-fault-found)). **One seed, a tiny model;** three seeds are still to be run. It changes nothing for Qwen4 yet.
- **RustingStrata notices [replies that go in circles](#replies-that-go-in-circles)** (patch 43): repeated text, also nearly the same, and an agent that makes the same call for the same result. By default only counted (`logs --day`);
  `--loop-guard act` or `redraw` does something about it. Also `--count-term`, a penalty for loops of short lines. **Compiled and unit-tested, never run on a card.**
- **Research: papers against loops** ([report, in German](<reports/Anti Loop Papers für Inference Engines.md>)): words repeated, thinking in circles, agents that repeat a step. Advice: detect and then act, instead of penalties all the time.
  Built the same day, see above. **No paper measured Qwen4 in IQ3_XXS.**
- **[Early exit, a router that knows the card, reading while a tool runs](#early-exit-router-reading-ahead-what-works-without-training),** each without training: `rusting run --draft-skip 20-35` drafts without the middle layers (answers stay),
  `STRATA_ROUTE_NEAR=1.5,2` prefers experts on the card but keeps the model's two strongest (answers change), `rusting ahead` lets the engine read a tool's result before the program sends it. `rusting tune` tries the first and tells the second.
  Compiled and checked with stand-ins only, **never run with the real engine or on a card.**
- **[An agent that goes in circles](#agents-in-circles) is noticed by RustingStrata itself** (patch 45, after [arXiv 2511.10650](https://arxiv.org/abs/2511.10650)): on by itself, only reports. `--cycles note` tells the model, `--cycles end` stops the agent. After the update: `rusting build`.
- **[DFlash2 for Qwen4](#rusting-dflash)** in `rusting run --dflash` and `rusting tune`, and patch 46: its window takes 11 MB of the card instead of 0.7 GB at 256K. Simulated only, no speed measured.
- **JEPA: [what it can bring here and what not](#was-jepa-hier-bringen-kann-und-was-nicht-recherchiert-am-29-dezember-2026)** (German): nothing for tok/s, two small tests are worth it. Our prototype has four ideas of [jepa.cpp](https://github.com/aselimc/jepa.cpp) now, among them
  [`plan`](research_notes/jepa_vla/README.md#bringing-the-arm-to-a-picture): the arm goes to what a picture shows.
- **An RTX 3060 beside the GTX 1660 and the RTX 2060 in the RustingStrata pool,** [in one PC](#rusting-three-cards) or [in three](#rusting-three-pcs): the pool measures how fast each card reads and writes and gives the faster one more
  chats; a PC whose card is taken by a game is skipped, and an answer that breaks off there goes on at the next one; `pool mode per-card --engine rusting` adds the name `all`; one model over all three keeps its window on the cards. Never run on three cards.
- **`rusting tune` decides about Strata's draft rule** ([patch 40](#strata-for-the-3060)): 3 drafts while the draft layer is 50, 80 or 30 % sure, with `--quick` only 50, and 50 again at the end of a full run. If this card writes faster with it,
  `start rusting` uses it by itself. Checked with made-up speeds only; no tuner run yet.
- **From Strata for the RTX 3060** ([what we looked at](#strata-for-the-3060)): up to 3 drafts while the draft layer is sure (patch 40, `--draft-min-p`). Compiled and unit-tested, **not measured on a card.**
- **[`--model abliterated`](#abliterated):** SC117's abliterated Qwen4 (GSQ-RCO IQ3_XXS, 15.5 GB, Apache 2.0) for RustingStrata, on one PC or as one model on two. `cluster --rusting me@laptop --model abliterated --download`
  fetches it on the laptop, checks its checksum and puts the n-gram table beside it. `--model NAME` also takes any Unsloth quant. Fixed on the way: in `cluster --rusting` the server could not open a model whose
  n-gram table is a link, as every `download UD-...` stores it. **Checked with stand-ins only: no download, no engine and no second PC ran.**
- **[A day of a coding agent on the GTX 1660, from the raw logs](#gtx-1660-server-day)** ([#48](https://github.com/BenediktChlopik/bun-engine/issues/48), gredo11dev; Strata, 31 GiB of RAM): 79 % of the time was reading prompts. Prompts of two pieces or more were read at 146 tok/s,
  shorter ones at 303; eleven times a chat fell back to its first 16,896 tokens; eleven requests were ended while they were read. **`bin/bun-engine logs --day`** counts the same for your own log, with Strata and RustingStrata.
- **Strata, from that log** ([what `strata run` sets](#strata-chat-cache); **not run on a card**): a GTX 16 reads long prompts piece by piece too, and a chat that its program changed goes on near the change (Strata's own options,
  same RAM, `--chat-cache plain` leaves them out). `strata tune` tries the other way of reading on small cards.
- **[`rusting load`](#hardware-load) tells what the CPU really computes** (RustingStrata [patch 41](RUSTING_PATCHES.md), `STRATA_CPU_STATS=1`, set by `rusting run`): the engine counts the seconds in which the CPU computed experts, for tokens and for prompts, and
  `rusting load` prints their share as "CPU work". `htop` shows 100 % either way, because waiting for the card looks like work there. Run with a tiny model on a simulated card. After the update: `rusting build`.
- **`rusting tune` judges by what the PC's figures jump by** ([single tries of the RTX 2060](#rtx-2060-measured)): a gain and a loss count only beyond what two runs of one setting differ by, and another way to draft is judged by
  writing. The laptop's run had not kept two drafts (41.4 against 36.0 tok/s), SpecFit (43.0) and prompts layer by layer (a long prompt at 531 against 416 tok/s). Below 24 GB of RAM the model file in huge pages is not tried
  any more (8.5 tok/s there). Checked with stand-ins.
- **[Is the hardware always fully used?](#hardware-load) No:** one chat uses about 28 % of what the PC can write (measured on a user's RTX 2060: 36 tok/s alone, 129 with eight chats), because a token passes 40 layers one
  after the other and card and CPU take turns. `nvidia-smi` and `htop` show 100 % all the same, since both wait in a loop. **Changed:** while a prompt is read the CPU now computes a part of the experts (`--prefill-cpu`
  by itself below 24 GB; `--no-prefill-cpu`), and a free second card of the PC joins by itself (`--gpu N`: one). `rusting tune` measures both against the old way. New: `bin/bun-engine rusting load` shows in a
  minute or two how busy card and CPU are with a running server. **Checked without a card only.** Settings of an earlier `rusting tune` were measured without both: `rusting tune --quick` measures again.
- **[`rusting tune` is shorter, and a stopped run is not lost](#rustingstrata-the-third-engine).** A full run on an RTX 2060 had taken 4 hours for 105 starts. Now settings that mostly change nothing share a start
  (about 75 starts instead of 110 on a 6 GB card), the settings for one chat are written after about 57 of them, every gain is written at once, and `--minutes N` stops by itself.
  New in it: prompt pieces of 1024 and 2048 tokens in a buffer of their own, a second build for every CPU (`rusting build --any-cpu`), which part of reading takes the time, and `--shelf` after
  a restart. Fixed: a setting tried behind the 22,500-token prompt was skipped behind the 120,000-token one. **Checked with a stand-in engine only.**
- **[Where the time goes](#bottlenecks):** the bottlenecks of a 6 GB card with 16 GB of RAM in order, with what is known about each, what removes it and what is still open. Both PCs of the tester are planned with
  16 GB now, the server with the GTX 1660 too: its measured speeds had 31 GiB and do not carry over, and the RAM comes first in the list. With less than 24 GB `rusting tune` starts from the bigger prompt pieces.
- **`bin/bun-engine hardware`** also names video memory that is in use before a model is loaded, and an IOMMU that translates every copy to the card (elsewhere 30 % slower reading).
  Both tuners print the limits it finds before their first start.
- **16 GB of RAM:** `start rusting` works out how much of the model file stays in RAM. Where that leaves little, chats put aside get less than 2 GB (`--cache-ram`), and a line `ram     :` says
  what helps. On a laptop with 15.4 GiB, 4 to 5 GiB of swap were in use during the tuning (#45). The figures are estimates.
- **[A program that hangs up leaves the queue](#a-program-hangs-up)** (RustingStrata [patch 39](RUSTING_PATCHES.md)): its request goes within half a second, and its prompt is no longer read to the end while others wait. A second try goes on where the first one stopped.
  A PC that disappears counts as gone after two minutes. The pool and `serve` now pass a hang-up on to every engine. `start rusting` sets it. **Tried on a simulated card only.** After the update: `rusting build`.
- **Plan, papers and forks tidied up:** finished items are deleted from the [plan](#-plan), and ✅ marks what is built among the [papers](#papers-and-their-state) and [forks](#-forks-that-may-be-faster-strata-and-llamacpp).
- **[One chat keeps both PCs busy](#one-chat-on-two-pcs)** (RustingStrata [patch 38](RUSTING_PATCHES.md)): in `cluster --rusting --users 1` the server computes a guessed next token while the laptop computes the one before. Calculated 42 instead of 39 tok/s.
  **Checked on a simulated card only.** After the update: `rusting build`.
- **[One build for all PCs](#one-build-for-all-pcs):** `rusting build` and `build` take the engine from another PC of the pool if it has this version, else compile it once and hand it to the others, through SSH. Starts fetch it
  too. **Checked with stand-ins only,** never between two PCs or with a real engine.
- **[What was read stays on the SSD](#chats-on-the-ssd)** (RustingStrata [patch 37](RUSTING_PATCHES.md)): `start rusting --shelf 8`. After a restart or another model in between, a chat of 30,000 tokens is there again in about a second instead of 1.5 to 3 minutes
  (calculated). New text is read as fast as before. Off unless asked. **In the engine it is only compiled, never run.** After the update: `rusting build`.
- **[HANDOFF.md](HANDOFF.md)** (German): what is measured, what has never run, the next steps and the traps, for whoever goes on here. State of 01:00.
- **[Raw logs](logs/2026-12-29/INDEX.md)** of gredo11dev's three PCs (builds, tuning, servers, the 190K test), 3.7 MB.
- **[Pool speeds](#pool-speed)** now show RustingStrata, the pool's standard engine, instead of llama.cpp. Only runs of the engine by others; Muse and several cards are not measured.
- **[RustingStrata is the standard engine everywhere](#which-engine-start-takes)** (before: Strata for Qwen4, llama.cpp for Muse): `start qwen`, `start muse`, `start share`, `get`, `bench qwen --tune` and the [pool](#pool-engines).
  It needs `rusting build` once, no `strata setup`. **`--llama`** is the switch for llama.cpp: `start qwen --llama`, `start muse --llama`, `start pool --llama`, `pool add ... --llama`, `pool mode ... --llama`.
  `--engine strata` keeps Strata. Pool files you already have keep their engine. **[Muse on RustingStrata](#rusting-muse) is new and has never run, not even with a small model;** the pool part was tried with
  stand-in servers, the rest is untested.
- **[First numbers from an RTX 2060](#rtx-2060-measured)** (#45, gredo11dev): RustingStrata with our patches writes 36 and reads 275 tok/s at 256K. `measure rusting` now uses the tuned window; `rusting tune` looks at drafts again at the end
  (this part has not been run yet).
- **`Q4_HOST=0.0.0.0` opens RustingStrata to the network** (#46): no `403 bad Host header` any more for this PC's own names and addresses, also with `cluster --deepseek`. Checked on the real server: 403 before, 200 after, and a foreign name still gets 403.
- **Strata's "reading the prompt" moves on inside a piece** (#43, [patch 10](patches/strata/README.md)): no more 30 s that look like a hang. The speed is the same.
- **llama.cpp moved to `fb89eb95f8`** (#42): seven of our 16 patches carried over. The 14 CUDA files with our changes compile with CUDA 13.1 for GTX 16/RTX 20 and RTX 30, and our IQ3 kernel gives the same bits. A whole build was stopped after 183 of 219 steps, without an error so far: **not linked, not run, speed not measured.**

### 2026-12-28

- **[Qwen4 as one model on two PCs](#qwen4-as-one-model-on-two-pcs):** `bin/bun-engine cluster --rusting me@laptop` starts it through SSH from the PC without the model files. Each PC holds only its part of the layers, both cards read
  every prompt at the same time, and with two chats both write all the time ([patches 29, 35 and 36](RUSTING_PATCHES.md)). In a simulation the same bits as two cards in one PC. **Never run on two PCs, no tok/s measured.** After the update: `rusting build` on both.
- **[Preserved thinking is no longer read again](#preserved-thinking)** (RustingStrata [patch 34](RUSTING_PATCHES.md)): an earlier reply goes into the next prompt with the tokens the model wrote. Before, a coding agent over the Messages API had the
  whole last reply read again after nearly every edit, with all its thinking. `start rusting` sets it; `--keep-thinking` also gives back thinking that your program leaves out. **Never run on a card.** After the update: `rusting build`.
- **[Pictures in the chat](#rusting-vision)** with Qwen4 on RustingStrata: `download vision` (614 MB), then `start rusting` takes photos and screenshots by itself. Costs nothing while no picture is read. Also a [list of add-ons](#rusting-addons) for Qwen4
  and what works here. Tried on a simulated card with drawn pictures, **not with the real file.**
- **[Four more patches for RustingStrata](RUSTING_PATCHES.md)** (30 to 33), what was worth building from the [research](#all-three-cards-best-settings-several-users-window): faster kernels that 1.9.1 has for AMD cards only; replies and turns that stay read, also with
  several chats, and chats put aside that are stored once instead of twice; the search of a long window on an RTX 2060's tensor cores; drafts with `--parallel` while a single chat writes. `rusting run` sets the ones that change no answer, `rusting tune` tries them all. **Never run on a card.** After the update: `rusting build`.
- **[Two PCs behind one address](#rusting-two-pcs):** `pool add laptop --url http://...` takes in the server of another PC, `pool add both --among laptop,qwen` makes one name for several. A chat goes back to the PC that has read it, a new one to a free PC, and if one PC is off the other answers.
  Works with every engine of the pool. Tested with stand-ins.
- **`rusting run` starts each card with the settings of the [research](#all-three-cards-best-settings-several-users-window):** an RTX 3060 keeps the window in 8 instead of 16 bits and gets our memory switches, a 6 GB card in a PC with 16 GB of RAM keeps it in 4 bits,
  all use one MTP draft, and an RTX 2060 reads up to 4,096 tokens at once. `--specfit` now really decides the number of drafts. `rusting tune` also measures behind a prompt of 120,000 tokens and compares several chats at once with a queue. **Not run on a card.**
- **[All three cards researched](#all-three-cards-best-settings-several-users-window)** (GTX 1660, RTX 2060, RTX 3060): what makes Qwen4 on RustingStrata read and write faster, for one or several users, and how large the window should be.
  The RTX 3060 should start with a window in 8 instead of 16 bits; an RTX 2060 in a laptop and a GTX 1660 in a server get a server each. All findings are in this README: measured speeds, window, reading, writing, 16 GB of RAM, several users, what we built and what is open. Nothing of it measured by us.
  **Corrected:** the simulated number of experts on a 6 GB card is 1,706, not 1,871 (5,618 on both cards, not 6,026): the experts of the layers 23 to 39 are larger than we had assumed.
- **Middle layers in loops** ([`start rusting --loops 2` or `3`](#rusting-loops), patch 27): RustingStrata's pull request 268, rebuilt so that nothing changes without the option, and with the newer adapter. By its makers half the
  thinking in planning and bug fixing, at 24 to 40 % less tok/s and with no better answers. Tried on a simulated card only.
- **[An RTX 3060 in a gaming PC joins the pool while nobody plays](#the-gaming-pc-helps-while-nobody-plays):** `start share` there, `pool remote qwen ADDRESS` here. When a game starts, the model leaves the
  card and the GTX 1660 or RTX 2060 goes on, also in the middle of an answer; after the game the 3060 comes back by itself. **Tested with stand-ins only, not with a real card or game.**
- **RustingStrata can use the FPGA boards** ([`--boards N`](#rusting-boards), patch 25): they compute whole expert layers in place of the CPU. `rusting tune` tries them and warns that answers can get worse.
  Only with simulated boards so far. Two models in the pool no longer open the same board with llama.cpp's plugin (`--fpga-first` was ignored there).
- **`fpga` is the [fourth engine](#fpga-the-fourth-engine)**: our own C++ engine, called `host` until now (the old name still works). In the pool it also runs without a board, on the CPU.
- **[RustingStrata for several users at once, and faster prompts](#several-users-at-once-and-faster-prompts-which-papers-fit):** ten papers read in parts, six of them built as patches 19 to 24: short messages first, prompts layer by layer,
  checkpoints for every chat, the right number of chats per step, short messages on the CPU, and chats that run ahead of each other. Off unless asked. **Never run on a card.**
- **`rusting tune` goes through every setting** of the engine and of our patches that can matter on the card, about 100 starts, and at the end through 2, 4 and 8 chats at once. `--quick` stays at about 17.
- **All of Bantam's engine changes are patches on our llama.cpp now** ([list](patches/llama.cpp/README.md)): the last two are uploading the next layer's experts ahead (15) and attention that reads only the
  chosen cells with the window in RAM (16). Without 16 our build copied the whole window to the card for every token then. Same answers on a software GPU, **never run on a card.** After an update: `bun-engine build`.
- **No engine code in this repository any more, only patches.** The own engine (before: `host/` and `fpga/`) is [TritFabric](https://github.com/flufy3d/TritFabric) as a submodule with [four patches](patches/tritfabric);
  `bun-engine build-host` fetches, patches and builds it, `bun-engine build` does it for the boards' plugin. Old build folders are renewed by themselves.
- **[`benchmarks/`](benchmarks)** holds everything that measures or estimates, also what was in `bench/` and the measuring scripts of `scripts/`. The commands stay the same.
- **The install guide opens a [pool with Qwen4 and Muse](#pool-qwen-muse)**, one of them loaded at a time because of the 16 GB of RAM. The speed tables also show **input tok/s**, how fast a new prompt is read.
- **RustingStrata on two cards** ([how](#rusting-two-cards)): one Qwen4 on each card, or one on both (`start rusting --gpu all`, `pool mode ... --engine rusting`). For one model on an RTX 2060 and a GTX 1660
  the simulated plan holds 6,026 instead of 1,871 experts in video memory at 256K. Never run on real cards.
- **[RUSTING_PATCHES.md](RUSTING_PATCHES.md)**: what the patches do, which are on, which overlap (none is there twice) and how each was checked. **Fixes:** patches 03 and 10 together could
  end in NaN, that is in nonsense, when the window outgrew a buffer (`rusting tune` tried just that pair); `--parallel` counted 66 MB per chat too much.
- **`rusting tune` tries every patch that fits the card** and says at the end what became of each; on an RTX 2060 it keeps patch 06 if it is faster. A finished `--quick` counts for the full run.
- **`rusting tune` uses what a GTX 1660 showed with Strata** ([#39](https://github.com/BenediktChlopik/bun-engine/issues/39), [table](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december)): it tries 85 MB of the window on the card first, `--quick` also tries 2 drafts and later expert
  swaps, and the end is a running server with a new prompt of 16,000 tokens and the next turn. **Fixes:** with 85 MB the engine did not start on a 6 GB card
  ([patch 18](patches/rustingstrata/README.md), shown with a simulated card: it starts and gives up 69 of 1,817 experts for them); the start of the long prompt could come from the cache in `tune`, `measure --fill` and
  `bench --fill`; now it is always unseen. Tested without a card, **never run on one.**
- **[Two Qwen4 talk with each other](#two-qwen4-talk-with-each-other):** `bun-engine pool talk "TOPIC"`, one command, also from an empty pool. JEPA predicts in latents what comes next and
  keeps them from going round in circles. RustingStrata is now an engine of the pool. **Tried with stand-ins only.**
- **They pass vectors instead of text:** RustingStrata patch 17, checked by itself before the first talk. Compiled, **never run.** After an update: `bun-engine rusting build`.
- **`pool talk` can do more:** `--task` (one works, the other reviews, a result in the end), `--continue`, `--join`, Ctrl-C for an early outcome, one more try after a broken answer.
- **[Five papers on shared representations read](#papers-gemeinsame-repräsentationen-platonic-representation-hypothesis)**, with what follows from them for our JEPA parts.
- **Correction: 300 tok/s reading is not reached.** gredo11dev's [new measurements](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december) ([#39](https://github.com/BenediktChlopik/bun-engine/issues/39)) show 154 tok/s for a new prompt of 16,000 tokens on a GTX 1660. The 368 that this page
  reported on 27 December do not hold for long prompts. **Writing holds: 33-34 tok/s**, also in chats of 168,000 tokens. 8,192 tokens of the window on the card stay the default, because that writes fastest.
- **This README checked from top to bottom:** what a user's GTX 1660 has shown by now is no longer called "never run", with the whole table of `tune`, plan and issue list up to date.
- **RustingStrata for 6 GB cards, set by itself** ([what changes](#rusting-patches)): five more patches (12 to 16). One is a fix: at 256K version 1.9.1 put next to no experts on a 6 GB
  card. The others: experts on the CPU about 1.9 times as fast (measured on another CPU), prompts read 2,048 instead of 512 tokens at once in room that the experts lend, a
  window in RAM that grows with the chat, several chats with 256K each. `rusting run` sets them, `--plain` does not. **Not run on a card, tok/s not measured.**
- **RustingStrata's CUDA path without a card** (`tests/standin_cuda`): a stand-in for the driver and the kernel compiler runs its kernels on the CPU and shows its memory plan for the real model. It found the fault above.
- **[Nine more patches for RustingStrata](patches/rustingstrata/README.md)** on a GTX 1660 or RTX 2060, from [forks](#faster-on-a-gtx-1660-or-rtx-2060-what-others-found) and [papers](#faster-on-a-gtx-1660-or-rtx-2060-what-papers-add): experts in the prompt buffer, buffers that grow
  with the chat, a cache for the window in RAM, computing while the SSD reads, int8 tensor cores for the RTX 2060, drafts by the experts on the card, LuckySpec and more.
  Each is a switch of its own and off by default; **`rusting tune` tries every one**, and what changes the answers it only reports. The engine's tests pass, its kernels compile for
  both cards, and the new kernels gave the right results on a CPU stand-in. **Never run on a card, speed unknown.**
- **[JEPA for robots, a prototype](research_notes/jepa_vla/README.md)** (item 0 of the [plan](#-plan)): a frozen V-JEPA 2 encoder with text, joint state and a policy head, a
  checked message format between planner and robot, and Qwen4 on RustingStrata as a possible planner. In a simulated arm it touches the named block in 300 of 300 new
  scenes. **Not run with the real V-JEPA 2 weights, a real robot or a real language model.** It changes no engine and no tok/s.

### 2026-12-27

- **RustingStrata 1.9.1, meant to be as fast as 1.9.0** ([how](#rustingstrata-the-third-engine)): new patch 02 moves a 66 MB copy from the card to the RAM, so as many experts fit as before. **Not run on a card, speed not measured.**
- **[What papers add for RustingStrata](#faster-on-a-gtx-1660-or-rtx-2060-what-papers-add)** on a GTX 1660 or RTX 2060: four searches and a look into the engine's source. No paper measured such a card, and settings
  (`--chunk 2048`, `--mtp 1`) come before any of them. Best fits: a draft length that counts the extra experts, and computing while the SSD reads. **Nothing built or measured.**
- **[How others made RustingStrata faster](#faster-on-a-gtx-1660-or-rtx-2060-what-others-found)** on a GTX 1660 or RTX 2060: settings, forks and what to leave alone, with sources. 1.9.0 beat 1.9.1 on a GTX 1660 SUPER. **Reports of others, nothing repeated or built in.**
- **[Guide for an RTX 2060](#with-the-rtx-2060)** with Strata or RustingStrata, and the [RustingStrata guide](#rustingstrata-the-third-engine) in three steps. **Never run on an RTX 2060.**
- **Fix:** `strata tune` and `rusting tune` dropped `--main 0` and `--mtp 0`, so with two cards they could tune the wrong one, and `rusting check` compared with drafts on.
- **33.4 tok/s writing on a GTX 1660 in a user's run** ([table](#11-qwen4-35b-a3b-on-a-gtx-1660-27-and-28-december); the 368 tok/s reading reported with it [do not hold for long prompts](#2026-12-28)), with Strata and
  8,192 tokens of the window on the card. `strata run` now does that by itself on a card of 8 GB or less. **Not repeated by us.**
- **Tuning can be stopped** ([how](#7a-nvidia-gpus-with-strata-recommended-for-gpus)): `strata tune` and `rusting tune` save every try and go on with the same command, show
  how far they are, have `--quick`, warm up first and measure every gain twice. `rusting tune` counts reading and writing together and says whether
  30 / 300 are reached. Tested with stand-ins, **never run on a card.**
- **Model files that are there are found:** `strata setup` and `rusting` look in the usual folders before 28 GB are downloaded
  ([how](#1-qwen4-on-a-gtx-1660-16-gb-ram-256k-window)). Issues #30 to #34 are [worked in and closed](#from-the-issues).
- **`rusting tune`, `rusting tune --prompt` and `rusting check`**, after Strata's ([what they try](#rustingstrata-the-third-engine)): they write
  `runs/rusting/start-tuned.sh`, which `start rusting` uses. The engine's own search is now `rusting calibrate`. Tested with a stand-in, **never run on a card.**
- **`measure` reports how fast the long prompt itself was read**, and `--only =NAME` takes exactly one setting: Strata and RustingStrata can be
  compared on the same prompt. Tested with stand-ins.
- **RustingStrata is back, as the third engine** ([guide](#rustingstrata-the-third-engine)): `rusting build | run`, `start rusting`, `measure rusting`. Now a
  submodule with patches like the others, first held at 1.9.0 for gredo11dev's tests. 256K by default, with the settings that start on a 6 GB card. **The launcher is
  tested with stand-ins; this build has not run on a card.**
- **300 tok/s for prompts on a GTX 1660, the goal:** `strata tune --prompt` measures unseen prompts, shows which part takes the time and keeps what
  reads faster. New Strata patch 09 (`STRATA_BF16_F32=1`): the hyper-connections no longer go through BF16, which this card has no hardware for.
  The whole engine builds with `nvcc` 12.8 for this card. **Not run on a card, speed unknown.**
- **`start` takes the faster engine:** `bench qwen --report` now also measures llama.cpp and says where the time goes; `start qwen` then uses whichever was
  faster on your card ([how](#which-engine-start-takes)). New: `start --engine`, `--users`, `--keys`, `--lora`, `get aitherzeal`, and `embed` and `speak` in
  the pool. Tested with stand-ins only.
- **FPGA, new core:** the convolution, the norms of q and k and the gated output norm of the linear attention exist and are simulated.
- **Strata and llama.cpp fit into one program**, CUDA code included ([`scripts/link_test.py`](scripts/link_test.py)): the way to a single binary is open. **Not run on a GPU.**
- **The GPU backend of `third_party/tritfabric/host/` compiles with `nvcc`** for the first time, after three small fixes. **Not run on a card.**
- **StepJEPA, three seeds:** no better than answering directly ([numbers](research_notes/stepjepa/README.md#three-seeds)).
- **All issues closed:** what they held is now in this README; [the table](#from-the-issues) says where, and what is still open.
- **Strata patch 08 links now** ([pull request 29](https://github.com/BenediktChlopik/bun-engine/pull/29) by gredo11dev): with `nvcc`, `strata build` for a GTX 16 stopped at the link step. **Speed not measured.**
- **Much less RAM** ([how](#less-ram)), after RustingStrata: `strata run` leaves the experts in the model file instead of locking about 14 GB of RAM, the
  window's copy grows with the chat, and parked chats take 2 GB at most. `--ram all` is the old way. llama.cpp's servers keep 1 GB of earlier chats
  instead of 8 GB, and `embed` needs 0.4 GB less. The llama.cpp part is measured on a CPU; Strata's **not run on a card**.
- **Prompt reading on a GTX 16** (Strata patch 08): a GTX 1660 has no tensor cores; with this option the prompt kernels do that math on the normal
  cores, the trick that made RustingStrata read prompts faster (137 against 343-366 tok/s [measured by a user](https://github.com/BenediktChlopik/bun-engine/issues/23)).
  `strata build` turns it on for a GTX 16; use `strata run --own`. Uses RustingStrata by Vasyl Trefilov. **Not run on a card, speed unknown.**
- **tandem.cpp in llama.cpp** (`4920558`): patches 11-14, off unless you start `tandem-server`; `bin/bun-engine tandem MODEL.gguf` compares both.
  On a tiny model on the CPU both gave the same answers. **Not run on a GPU.**
- **Engine versions stay put** (`b349c5c`, `768a45c`): `strata setup` takes the engine of the recorded release only; the guide has the
  [versions and the way back](#recorded-versions-29-december-2026).
- **Engines update with git** (`7d75745`, `c93a896`, `d5a1be8`): llama.cpp, Strata and Bantam are submodules, our changes are patch files,
  `scripts/update_engine.py` moves an engine to a newer version and a daily GitHub job offers it as a pull request. The job has never run.
- **Six commands** (`ada23ef`): `status`, `get`, `start`, `stop`, `logs` and `bench`. Tried with stand-ins only.
- **One RTX 3060 alone** is now an answer in both questionnaires, with its own list of forks to test.
- **`pool` is the 7th command:** it took over `model` (`pool add|load|unload|swap|remove`); card groups are now `pool group` and `pool ungroup`. The old words still work. Tried with stand-ins only.
- **Plan** (`63ab68a`, `a35ec07`): the GTX 1660 comes first, `pool` becomes the 7th command, and parts move between the engines only after measuring.
- **RustingStrata removed**: the repository now has two engines, Strata and llama.cpp. What it had for this PC lives on as Strata patches 06 and 07; the `rusting` commands below were gone until the engine came back the same evening (first entry). **Not run on a card.**
- **One command line** (`f580730`): `bin/bun-engine` took over everything `scripts/bantam.sh` did, and the script is gone. Same names, only `model` is now `split-model`; `start` also takes `bantam`, `cluster`, `ternary` and `host` ([guide](#-dashboard-and-command-line)). Compared with the old script using stand-ins, **not run on a card**.
- **RustingStrata drafting** (`a8b4808`, `612b8b6`): `rusting run --bridge` (DraftBridge) and `--specfit` (SpecFit's draft length), both off unless asked. **Not measured**; a first version from the same morning had no effect with `--fast` and was replaced.
- **`measure rusting`** (`a3e8288`): these settings on one card in one report.
- **`rusting tune` and `rusting run --fast`** (`2afc017`, `77464e9`): tune tries settings on your PC; `--fast` uses a smaller KV cache and drafts from the context, so answers can differ slightly. **Not measured.**
- **GTX 1660 is the target card** (`a1b592a`, `7f43cce`), sometimes an RTX 2060: the [install guide](#1-qwen4-on-a-gtx-1660-16-gb-ram-256k-window) leads with it.

<details>
<summary>All 22 commits of 2026-12-27</summary>

- [`d5a1be8`](https://github.com/BenediktChlopik/bun-engine/commit/d5a1be8) chore: daily GitHub job that offers engine updates as pull requests
- [`4920558`](https://github.com/BenediktChlopik/bun-engine/commit/4920558) **host: tandem.cpp's changes as llama.cpp patches 11-14 (off unless tandem-server or LLAMA_TANDEM=1), and bun-engine tandem to compare**
- [`63ab68a`](https://github.com/BenediktChlopik/bun-engine/commit/63ab68a) docs: PLAN brought up to date: GTX 1660 first, third-engine decision, pool as 7th command, paper states
- [`768a45c`](https://github.com/BenediktChlopik/bun-engine/commit/768a45c) docs: INSTALLATION records the engine versions and how to go back
- [`a35ec07`](https://github.com/BenediktChlopik/bun-engine/commit/a35ec07) docs: PLAN speed details: GTX 1660 writing code row, computed by estimate_tps.py
- [`b349c5c`](https://github.com/BenediktChlopik/bun-engine/commit/b349c5c) **host: strata setup takes the engine of the recorded release only, else compiles the recorded commit**
- [`66ba7ac`](https://github.com/BenediktChlopik/bun-engine/commit/66ba7ac) docs: README forks with a questionnaire, changelog; PLAN engines stay updatable with git
- [`c93a896`](https://github.com/BenediktChlopik/bun-engine/commit/c93a896) chore: scripts/update_engine.py moves an engine to a newer version and keeps our patches
- [`7d75745`](https://github.com/BenediktChlopik/bun-engine/commit/7d75745) chore: engines as git submodules with patches; RustingStrata removed
- [`ada23ef`](https://github.com/BenediktChlopik/bun-engine/commit/ada23ef) **host: six commands on top of bin/bun-engine: status, get, start, stop, logs, bench (PLAN.md section 10, step 2)**
- [`1518375`](https://github.com/BenediktChlopik/bun-engine/commit/1518375) docs: plan one binary with six commands (PLAN.md section 10)
- [`c01a1cd`](https://github.com/BenediktChlopik/bun-engine/commit/c01a1cd) docs: command line guide, dashboard section and changelog in the README; new dashboard screenshot
- [`f580730`](https://github.com/BenediktChlopik/bun-engine/commit/f580730) **host: bin/bun-engine takes over scripts/bantam.sh, which is removed**
- [`b406736`](https://github.com/BenediktChlopik/bun-engine/commit/b406736) docs: rusting --bridge, --specfit and measure rusting
- [`a3e8288`](https://github.com/BenediktChlopik/bun-engine/commit/a3e8288) bench: measure rusting, the drafting settings of RustingStrata on one card in one report
- [`612b8b6`](https://github.com/BenediktChlopik/bun-engine/commit/612b8b6) **host: rusting run --bridge and --specfit; --fast allows context drafts of 8 tokens**
- [`a8b4808`](https://github.com/BenediktChlopik/bun-engine/commit/a8b4808) **host: rustingstrata: DraftBridge as one chain and SpecFit's draft length, both off unless asked**
- [`4866f0b`](https://github.com/BenediktChlopik/bun-engine/commit/4866f0b) host: rustingstrata: linear DraftBridge (STRATA_DRAFTBRIDGE=1) and SpecFit's tree choice (not wired)
- [`77464e9`](https://github.com/BenediktChlopik/bun-engine/commit/77464e9) **host: rusting --fast (q4 KV, one MTP draft, context drafts)**
- [`2afc017`](https://github.com/BenediktChlopik/bun-engine/commit/2afc017) **host: rusting tune, RustingStrata's calibrate on the same card and window as run**
- [`7f43cce`](https://github.com/BenediktChlopik/bun-engine/commit/7f43cce) docs: install guide leads with Qwen4 on the GTX 1660; README speed table lists the card
- [`a1b592a`](https://github.com/BenediktChlopik/bun-engine/commit/a1b592a) docs: AGENTS names the GTX 1660 (sometimes the RTX 2060) as the target card

</details>

### 2026-12-26

- **A second engine for the GTX 1660 and RTX 2060**: the source of [RustingStrata](https://github.com/RustingStudio/RustingStrata) 1.9.0 is in the repository (removed a day later), with
  `bin/bun-engine start rusting`. Its testers report 54 tok/s on a GTX 1660 SUPER (Qwen4 IQ2_XXS, 32 GB RAM); not measured here.
- **Parts of Strata forks** (`d5df7e6`, `b474f4c`): three kernels in `strata build`, and a second Muse engine, `muse --glimmer15`, both for the RTX 3060 ([how](#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060)). Built, **not run on a card**; the speed gain is unknown.
- **Two pool modes** (`2735604`): `bun-engine pool mode per-card` gives each model a card, `bundled` gives one model all cards.
- **Boards, safety and measuring** (not run on a GPU or a real board): boards [stop on a fault or above 90 C](docs/bantam.md#emergency-stop), time per
  layer as CSV, a new `hardware` command, a [measuring protocol](docs/benchmarking.md), `tune` picks `--miss-share`, and experts used together can share a
  matrix. With a random-weight model and a simulated board, every mode of `cluster` (also two users and `--mtp`) passed through llama.cpp.
- **Muse on Strata** (`strata setup --muse`, `muse --strata`): the 3-bit or Q4_K file on Strata, to [compare](docs/muse.md#muse-on-strata) with llama.cpp. **Not run on a card.**
- **Text to speech** (`c5c864b`): `bun-engine start speak` serves [NeuTTS Mini 1](#speech-text-to-speech) on the CPU with an OpenAI-compatible API, on this PC only. Tried with stand-ins, **not yet with the model**.
- **Implemented and open** (`5f482e0`): a checklist of what is built and what is still to do.
- **An RTX 2060 or GTX 1660 alone at 256K** (`c0885e0`, `cf8dc9c`): on a card of 8 GB or less `strata tune` keeps less of the window on the card. The [guide](#each-card-alone-at-256k-tune-and-measure) has the tune and measure steps per card. **Not run on a GPU.**
- **`measure qwen`** (`de2e064`): the report shows the most RAM and swap in use, and also tries the window in 4 bits. **Nothing measured on a card yet.**
- **Plan** (`040ddb1`, `eccdd2d`): Muse through Strata, and a [model above 100B on three cards](#11-a-100b-model-on-three-cards) with 256K and 2 connections. Nothing built yet.
- **Install guide on the tool** (`0bf45b8`): the [guide](#bun-engine-start-stop-status-and-a-web-page) starts, stops and checks the Muse, Qwen4, embedding and pool servers with `bin/bun-engine`.
- **256K window on 16 GB of RAM** (`069dcc5`): the [install guide](#1-qwen4-on-a-gtx-1660-16-gb-ram-256k-window) for Qwen4 offloads to the SSD instead of asking for a smaller window or more RAM. **Not run on real hardware.**
- **Fix** (`45e11a1`): with a 64K window `strata tune` skipped all its long-prompt tries.
- **Strata on a GTX 1660** (`99a300b`): `strata tune` tries settings for a card without tensor cores, and keeps exact ones that only read prompts faster ([notes](#a-gtx-1660-computes-the-model)). **Not run on a GPU.**
- **Several Qwen4 in the pool** (`b189c8b`): [copies](#-several-models-the-pool) share one loaded model, or each card gets its own; `bun-engine model use` and **Run these** pick which run. Tried with stand-ins, **not on a card**.
- **`bun-engine`** (`83e7e72`): `start`, `stop`, `status` and `logs` for muse, qwen, embed and the pool, in the background ([commands](#bun-engine-start-stop-status-and-a-web-page)). Tried with stand-ins and a tiny model on the CPU, **not on a card**.
- **[Web page](#-dashboard-and-command-line)** (`83e7e72`): `bun-engine web`, a dark page with the same commands, reachable from this PC only and protected by a key in its link.
- **The web page follows the tool** (`69d8637`): it is built from the command table of `bun-engine`, so new commands, options and servers appear by themselves, also while it runs.
- **Models in the running pool** (`92af83c`): `bun-engine model add|load|unload|switch`; the other models keep running. With one card, `switch` swaps Muse and Qwen4 (**not tried with the real models**).
- **Muse setup fixes** (`4fb643c`, `ee7eed0`, `850b021`, `fa5925c`): the planner tries `--ub 32` before it leaves a layer off the card, a set `MUSE_MODEL` is announced, and two fixes for the model downloads (one for NixOS).
- **Coding adapter** (`c6ac530`): `lora` reads the DeepSeek adapter as published.
- **Coding tasks** (`8889bb1`): small tasks to compare a model with and without its adapter.
- **Plan** (`71f8112`): [the plan](#-plan) lists open work only, the Muse ternary hybrid on the 3060 first.
- **Papers** (`66a0ac6`): popular new inference engine papers, with a click-through [questionnaire](#-questionnaire-which-paper-fits-you).
- **`measure muse|qwen`** (`a8bb37f`): every measuring step of [the plan](#-plan) in one command, with one report to send back. **Nothing measured on a card yet.**
- **`strata build`, `strata run --own`** (`9cac2e2`): the pinned Strata compiled unchanged, beside the installed engine (LuckySpec step 1). Compiles with CUDA 12.8, **never run on a GPU**.
- **`embed`** (`04ea783`): [embeddings](#embeddings-for-search-in-your-own-files) with Qwen3-Embedding-0.6B on the CPU (`download embed`). Tried with a stand-in model only.
- **Muse ternary hybrid leads** (`5a9b970`): the main path on one RTX 3060 in INSTALLATION.md, Q4_K second.
- **StepJEPA control** (`571aad3`): without the JEPA loss it does worse; with it, still no better than answering directly (tiny model, 1 seed).
- **`muse --lookup`** (`ec914b9`): drafts from project files, reference texts and earlier requests (AgSpec). **tok/s: not measured.**
- **`muse --draft-alpha`** (`475515e`): draft length by the draft model's confidence (LibraSpec). **tok/s: not measured.**
- **Fix** (`73db222`): `muse --dflash` also drafts with a plain DFlash file; before, such a run had no drafting.
- **`muse --fast`** (`c8c32e8`): downloads a small DFlash2 draft and the GSQ-RCO IQ3_XXS file (`download muse-fast`, checksums checked). Drafts 4 tokens with `-b 1024` and draft ubatch 256, leaves the draft out when it would push layers to the CPU. **tok/s: not measured.** The earlier one-card figures stay the reference (see below).
- **`muse --kv-host`** (`ab0258c`): keeps the full-attention KV cache in RAM (937 MiB at 256K) and runs its attention on the CPU; the cache types stay q4_0. Tokens match with and without the flag on a tiny random model. **tok/s: not measured.**

<details>
<summary>All 78 commits of 2026-12-26</summary>

- [`9b25dc9`](https://github.com/BenediktChlopik/bun-engine/commit/9b25dc9) **host: rusting build | run, a second Qwen4 engine for the GTX 1660 and RTX 2060**
- [`2695b04`](https://github.com/BenediktChlopik/bun-engine/commit/2695b04) chore: copy RustingStrata 1.9.0 into third_party/rustingstrata
- [`eece81c`](https://github.com/BenediktChlopik/bun-engine/commit/eece81c) docs: measuring protocol; README and PLAN up to date
- [`edf373d`](https://github.com/BenediktChlopik/bun-engine/commit/edf373d) **host: hardware, a command that names what limits this PC**
- [`16b21bc`](https://github.com/BenediktChlopik/bun-engine/commit/16b21bc) bench: tune picks --miss-share by measuring
- [`7218d1d`](https://github.com/BenediktChlopik/bun-engine/commit/7218d1d) host: experts that are chosen together can share a down matrix (scripts/expert_groups.py, BUN_ENGINE_EXPERT_GROUPS)
- [`fbd7603`](https://github.com/BenediktChlopik/bun-engine/commit/fbd7603) **host: boards stop on a fault or above the temperature limit; time per layer as CSV (BUN_ENGINE_TRACE)**
- [`3411cd4`](https://github.com/BenediktChlopik/bun-engine/commit/3411cd4) **host: Muse on Strata, to compare with llama.cpp (strata setup --muse, muse --strata)**
- [`c200c42`](https://github.com/BenediktChlopik/bun-engine/commit/c200c42) docs: README changelog for the Strata fork parts and the pool modes
- [`8f57634`](https://github.com/BenediktChlopik/bun-engine/commit/8f57634) docs: Strata fork kernels, the second Muse engine and the two pool modes
- [`2735604`](https://github.com/BenediktChlopik/bun-engine/commit/2735604) **host: bun-engine pool mode per-card|bundled writes the pool for this PC's cards**
- [`b474f4c`](https://github.com/BenediktChlopik/bun-engine/commit/b474f4c) **host: muse --glimmer15, the Muse engine of alesha-pro/strata on an RTX 30 card (build-glimmer15, shell-glimmer.nix for CUDA 13)**
- [`d5df7e6`](https://github.com/BenediktChlopik/bun-engine/commit/d5df7e6) **host: three kernels out of Strata forks in "strata build", each off unless named; tune --own tries them on an RTX 30**
- [`6584c05`](https://github.com/BenediktChlopik/bun-engine/commit/6584c05) docs: README changelog: the Strata speed model is an estimate, fa38a2d is not FPGA work
- [`e6e8ae8`](https://github.com/BenediktChlopik/bun-engine/commit/e6e8ae8) docs: add what is only planned or prepared to PLAN and README
- [`27ccc67`](https://github.com/BenediktChlopik/bun-engine/commit/27ccc67) docs: README changelog for text to speech
- [`8282c5b`](https://github.com/BenediktChlopik/bun-engine/commit/8282c5b) docs: text to speech in the guide, plan, checklist and web page screenshot
- [`c5c864b`](https://github.com/BenediktChlopik/bun-engine/commit/c5c864b) **host: speak, a text to speech server with NeuTTS Mini 1 on the CPU (#19)**
- [`5f482e0`](https://github.com/BenediktChlopik/bun-engine/commit/5f482e0) docs: README section with checkboxes for what is implemented and what is open
- [`4db24da`](https://github.com/BenediktChlopik/bun-engine/commit/4db24da) docs: README changelog and web page section up to date, new screenshot
- [`cf8dc9c`](https://github.com/BenediktChlopik/bun-engine/commit/cf8dc9c) docs: an RTX 2060 or GTX 1660 alone at 256K: tune and measure
- [`de2e064`](https://github.com/BenediktChlopik/bun-engine/commit/de2e064) bench: measure qwen reports RAM and swap and tries the window in 4 bits (#14, #16)
- [`c0885e0`](https://github.com/BenediktChlopik/bun-engine/commit/c0885e0) **host: strata tune: less of the window on a card of 8 GB or less (#14, #16)**
- [`eccdd2d`](https://github.com/BenediktChlopik/bun-engine/commit/eccdd2d) docs: plan a 100B+ model on three cards with 256K and 2 connections
- [`65da9ef`](https://github.com/BenediktChlopik/bun-engine/commit/65da9ef) docs: changelog for the install guide on bin/bun-engine
- [`0bf45b8`](https://github.com/BenediktChlopik/bun-engine/commit/0bf45b8) docs: the install guide starts and stops servers with bin/bun-engine
- [`040ddb1`](https://github.com/BenediktChlopik/bun-engine/commit/040ddb1) docs: plan Muse through Strata and DeepSeek V4 Flash on three cards
- [`b640aba`](https://github.com/BenediktChlopik/bun-engine/commit/b640aba) docs: README changelog for 256K on 16 GB and the tune fix
- [`069dcc5`](https://github.com/BenediktChlopik/bun-engine/commit/069dcc5) docs: Qwen4 with a 256K window on 16 GB of RAM, offloading to the SSD
- [`45e11a1`](https://github.com/BenediktChlopik/bun-engine/commit/45e11a1) fix: strata tune: the long prompt fits the window
- [`ffd0ee3`](https://github.com/BenediktChlopik/bun-engine/commit/ffd0ee3) docs: README changelog for the GTX 1660
- [`99a300b`](https://github.com/BenediktChlopik/bun-engine/commit/99a300b) **host: strata tune for a GTX 1660**
- [`eda2fc1`](https://github.com/BenediktChlopik/bun-engine/commit/eda2fc1) docs: the target PC has 16 GB of RAM; Qwen4 on an RTX 2060 or GTX 1660 is section 1 of the install guide
- [`b189c8b`](https://github.com/BenediktChlopik/bun-engine/commit/b189c8b) **host: several Qwen4 models in the pool: copies that share one server, own instances per card, model use on the CLI and web page**
- [`0591eb0`](https://github.com/BenediktChlopik/bun-engine/commit/0591eb0) docs: README changelog, the web page follows the tool
- [`25222cc`](https://github.com/BenediktChlopik/bun-engine/commit/25222cc) docs: the web page follows updates of bun-engine, new screenshot
- [`69d8637`](https://github.com/BenediktChlopik/bun-engine/commit/69d8637) **host: the web page of bun-engine is built from the tool's command table and follows updates**
- [`a9ffba4`](https://github.com/BenediktChlopik/bun-engine/commit/a9ffba4) docs: README section on the web page, with a screenshot
- [`3e3fe61`](https://github.com/BenediktChlopik/bun-engine/commit/3e3fe61) docs: README changelog, the remaining highlights and the last commit of 26 December
- [`63f8b7c`](https://github.com/BenediktChlopik/bun-engine/commit/63f8b7c) docs: README changelog with bun-engine, its web page and the pool, all commits of 26 December
- [`35f3936`](https://github.com/BenediktChlopik/bun-engine/commit/35f3936) docs: bun-engine, its web page and model management in the pool
- [`83e7e72`](https://github.com/BenediktChlopik/bun-engine/commit/83e7e72) **host: bun-engine, a command line tool and web page for the servers and the pool**
- [`92af83c`](https://github.com/BenediktChlopik/bun-engine/commit/92af83c) **host: pools: models are loaded and unloaded while the pool server runs**
- [`08e1586`](https://github.com/BenediktChlopik/bun-engine/commit/08e1586) docs: README updates with measure, strata build and embed
- [`571aad3`](https://github.com/BenediktChlopik/bun-engine/commit/571aad3) docs: StepJEPA without the JEPA loss, 1 seed
- [`04ea783`](https://github.com/BenediktChlopik/bun-engine/commit/04ea783) **host: embed, a small embedding model beside the chat model**
- [`9cac2e2`](https://github.com/BenediktChlopik/bun-engine/commit/9cac2e2) **host: strata build, the pinned engine compiled unchanged (LuckySpec step 1)**
- [`a8bb37f`](https://github.com/BenediktChlopik/bun-engine/commit/a8bb37f) **host: measure muse|qwen, every measuring step of the plan in one command**
- [`5a9b970`](https://github.com/BenediktChlopik/bun-engine/commit/5a9b970) docs: INSTALLATION leads with the Muse ternary hybrid on one RTX 3060
- [`71f8112`](https://github.com/BenediktChlopik/bun-engine/commit/71f8112) docs: PLAN.md keeps open work only, Muse ternary hybrid on the 3060 first
- [`252c88b`](https://github.com/BenediktChlopik/bun-engine/commit/252c88b) chore: merge PR #9, Muse ternary GPU fit and install check fixes
- [`a1a879a`](https://github.com/BenediktChlopik/bun-engine/commit/a1a879a) docs: fix Muse install checks, say how much video memory the ternary files need
- [`4fb643c`](https://github.com/BenediktChlopik/bun-engine/commit/4fb643c) fix: muse planner tries --ub 32 before it leaves a layer off the GPU
- [`c3e6f9c`](https://github.com/BenediktChlopik/bun-engine/commit/c3e6f9c) chore: merge PR #6, coding LoRA tools and StepJEPA prototype
- [`17ea359`](https://github.com/BenediktChlopik/bun-engine/commit/17ea359) chore: merge PR #8, Muse setup fixes
- [`bdad853`](https://github.com/BenediktChlopik/bun-engine/commit/bdad853) fix: muse\_check compares with an f16 KV cache
- [`ee7eed0`](https://github.com/BenediktChlopik/bun-engine/commit/ee7eed0) fix: an exported MUSE\_MODEL no longer changes the file unnoticed
- [`7dbbd9b`](https://github.com/BenediktChlopik/bun-engine/commit/7dbbd9b) host: checksums for download muse and muse-q4k
- [`850b021`](https://github.com/BenediktChlopik/bun-engine/commit/850b021) fix: download muse and muse-ternary take the files from compat/
- [`fa5925c`](https://github.com/BenediktChlopik/bun-engine/commit/fa5925c) fix: model downloads through dl.sh run on NixOS
- [`66a0ac6`](https://github.com/BenediktChlopik/bun-engine/commit/66a0ac6) docs: popular new inference engine papers and a click-through questionnaire in the README
- [`05310b8`](https://github.com/BenediktChlopik/bun-engine/commit/05310b8) chore: merge main
- [`bea9e67`](https://github.com/BenediktChlopik/bun-engine/commit/bea9e67) docs: first StepJEPA run against Chain-of-Thought (issue 4)
- [`e5f7fba`](https://github.com/BenediktChlopik/bun-engine/commit/e5f7fba) fix: StepJEPA also learns from the teacher-forced pass
- [`a554f3a`](https://github.com/BenediktChlopik/bun-engine/commit/a554f3a) docs: every commit in the README changelog, main features in bold
- [`55d1ffc`](https://github.com/BenediktChlopik/bun-engine/commit/55d1ffc) INSTALLATION: Muse Q4\_K as main path on one RTX 3060, Muse ternary as second option
- [`88bb505`](https://github.com/BenediktChlopik/bun-engine/commit/88bb505) docs: README without the speculative wild combinations
- [`26b02da`](https://github.com/BenediktChlopik/bun-engine/commit/26b02da) docs: muse --draft-alpha and --lookup; why ReTopK is not built
- [`ec914b9`](https://github.com/BenediktChlopik/bun-engine/commit/ec914b9) **host: muse --lookup, drafts from project files and earlier requests (AgSpec, patches/fast-engine/06)**
- [`475515e`](https://github.com/BenediktChlopik/bun-engine/commit/475515e) **host: muse --draft-alpha, draft length by the draft model's confidence (LibraSpec, patches/fast-engine/05)**
- [`73db222`](https://github.com/BenediktChlopik/bun-engine/commit/73db222) fix: muse --dflash drafts with a plain DFlash file too (spec-type draft-dflash)
- [`afd77c3`](https://github.com/BenediktChlopik/bun-engine/commit/afd77c3) README: Updates section with tok/s summary from all commits
- [`ab0258c`](https://github.com/BenediktChlopik/bun-engine/commit/ab0258c) **host: muse --kv-host and own KV types for sliding-window layers (patches/fast-engine/04)**
- [`c8c32e8`](https://github.com/BenediktChlopik/bun-engine/commit/c8c32e8) **host: muse --fast for more tok/s on one 12 GB card: small DFlash2 draft and GSQ-RCO IQ3\_XXS**
- [`05e984b`](https://github.com/BenediktChlopik/bun-engine/commit/05e984b) bench: StepJEPA against chain-of-thought on small tasks (issue 4)
- [`d1ca07f`](https://github.com/BenediktChlopik/bun-engine/commit/d1ca07f) docs: steps for the ready-made coding adapter (issue 2)
- [`c6ac530`](https://github.com/BenediktChlopik/bun-engine/commit/c6ac530) **host: lora reads the DeepSeek adapter as published and joins paired weights (issue 2)**
- [`8889bb1`](https://github.com/BenediktChlopik/bun-engine/commit/8889bb1) bench: coding tasks to compare a model with and without its adapter (issue 2)

</details>

### 2026-12-25

- **256K on one 12 GB card** (`e46c256`, `96504e6`, `4b8cde1`): `muse` picks the KV type and buffers to fit, uses a q4_0 KV cache by default, and prints where the video memory goes (`--plan-compare`). Figures are llama.cpp's estimate for the released file sizes, not measured on a card.
- **RTX 3060 12 GB as main card** (`0d22fd9`, `001ba38`): `muse` puts the 3060 first and fills faster cards first; pool config and estimates added. Target PC in the docs: NixOS, Ryzen 7 5800X, 24 GB RAM.
- **Muse drafts from repeated text by default** (`269326f`): n-gram drafting, no extra model.
- **Faster IQ3 token kernel for Ampere** (`a7b2196`): ported from 0xVirlx (MIT, `patches/fast-engine/LICENSE-0xVirlx`). Output sums unchanged in `tests/bantam/iq3_kernel_check.py`. Compiled with nvcc 12.0, **never run on a GPU**.
- **`download muse-iq3`** (`084cecf`): 3-bit Muse file with checksum check; `--verify-only` available.
- **Ternary Muse files** (`28a2868`, `5db5c03`): HCHs' TQ1_0 files run through llama.cpp on GPUs; `download muse` fetches the ternary hybrid.
- **Strata as second GPU engine** (`80ce154`, `fa38a2d`): setup, run, tune and check commands; slower cards hold experts or layers; 256K window. Speed model for RTX 2060 + GTX 1660, an estimate.
- **Several users** (`7d214ca`, `8c0a93a`): `muse --users N` and `serve --muse` share the speed equally between users.
- **Hardware pools** (`0540279`): several models behind one address, each with its own GPUs (or a share), boards and cores.
- **Coding LoRA for Qwen4** (`891c0d3`, `a55249a`, `a30c9f2`): train, convert, switch, merge and compare an adapter. **No adapter has been trained**; the tools are tested only with a tiny model on CPU.
- **`strata --label`** (`8005a85`): run your own model beside the official one.
- **FPGA core** (`9d383f6` to `0914f7b` and related): new core computes ggml's IQ3_XXS, IQ3_S and IQ4_XS, with exchange between boards and an output block. **Simulation only**; speeds come from simulated times.
- **NixOS build fix** (`059f720`): the FPGA plugin builds on NixOS; built on Ubuntu, not yet tried on NixOS.
- **Project rename** (`ac97445`, `e38192d`): from the earlier name to `bun-engine`.

<details>
<summary>All 73 commits of 2026-12-25</summary>

- [`1d8c6db`](https://github.com/BenediktChlopik/bun-engine/commit/1d8c6db) docs: README files for the target PC of issue 5
- [`a30c9f2`](https://github.com/BenediktChlopik/bun-engine/commit/a30c9f2) docs: the coding LoRA to use is the DeepSeek-distilled one (issue 2); 256K and NixOS notes
- [`e46c256`](https://github.com/BenediktChlopik/bun-engine/commit/e46c256) **host: muse keeps 256K on one 12 GB card and shows where the memory goes (issue 5)**
- [`059f720`](https://github.com/BenediktChlopik/bun-engine/commit/059f720) fix: build the FPGA plugin on NixOS (issue 5)
- [`96504e6`](https://github.com/BenediktChlopik/bun-engine/commit/96504e6) host: muse uses a q4\_0 KV cache by default
- [`eedc003`](https://github.com/BenediktChlopik/bun-engine/commit/eedc003) docs: the target PC is NixOS with an RTX 3060 12 GB and 24 GB of RAM (issue 5)
- [`4b8cde1`](https://github.com/BenediktChlopik/bun-engine/commit/4b8cde1) host: muse chooses KV type and buffers to fit; accept padded shapes; say when video memory is taken
- [`6a5b3e4`](https://github.com/BenediktChlopik/bun-engine/commit/6a5b3e4) fix: a failed FPGA plugin no longer stops build-fast
- [`55c4de5`](https://github.com/BenediktChlopik/bun-engine/commit/55c4de5) Add StepJEPA experiment plan on Muse Glimmer 1.5 30B
- [`afa75a1`](https://github.com/BenediktChlopik/bun-engine/commit/afa75a1) docs: a ready-made coding adapter from Hugging Face, untested
- [`a55249a`](https://github.com/BenediktChlopik/bun-engine/commit/a55249a) docs: the LoRA tools and what was tested of them
- [`891c0d3`](https://github.com/BenediktChlopik/bun-engine/commit/891c0d3) **host: train, convert, switch, merge and compare a LoRA adapter for Qwen4 (issue 2)**
- [`8005a85`](https://github.com/BenediktChlopik/bun-engine/commit/8005a85) host: strata --label runs a model of your own beside the official one
- [`001ba38`](https://github.com/BenediktChlopik/bun-engine/commit/001ba38) docs: Muse on one RTX 3060, root files updated
- [`084cecf`](https://github.com/BenediktChlopik/bun-engine/commit/084cecf) host: download muse-iq3, with a checksum check
- [`269326f`](https://github.com/BenediktChlopik/bun-engine/commit/269326f) **host: muse drafts from repeated text by default**
- [`a7b2196`](https://github.com/BenediktChlopik/bun-engine/commit/a7b2196) **host: faster IQ3 token kernel for Ampere cards, ported from 0xVirlx**
- [`4d179cd`](https://github.com/BenediktChlopik/bun-engine/commit/4d179cd) docs: repository banner
- [`fd453e9`](https://github.com/BenediktChlopik/bun-engine/commit/fd453e9) docs: the plan's estimates and the 16 GB target
- [`a75ef26`](https://github.com/BenediktChlopik/bun-engine/commit/a75ef26) docs: NixOS in the install guide, RTX 3060 alone in the speed tables
- [`ae6695b`](https://github.com/BenediktChlopik/bun-engine/commit/ae6695b) docs: install guide for the RTX 3060 12 GB
- [`c1fd022`](https://github.com/BenediktChlopik/bun-engine/commit/c1fd022) docs: the RTX 3060 pool needs more than 16 GB of RAM
- [`aa04054`](https://github.com/BenediktChlopik/bun-engine/commit/aa04054) docs: issues 1 and 2 are planned in the plan
- [`91ed580`](https://github.com/BenediktChlopik/bun-engine/commit/91ed580) **host: drafts from outside the chat in Strata (AgSpec-style draft store)**
- [`e175844`](https://github.com/BenediktChlopik/bun-engine/commit/e175844) docs: model download pages in the install guide
- [`0d22fd9`](https://github.com/BenediktChlopik/bun-engine/commit/0d22fd9) **host: Muse with an RTX 3060 12 GB: main card, faster cards filled first, pool config and estimates**
- [`ee0f017`](https://github.com/BenediktChlopik/bun-engine/commit/ee0f017) docs: the target machine has 16 GB of RAM; pools warns about several models on it
- [`698a017`](https://github.com/BenediktChlopik/bun-engine/commit/698a017) docs: link the LuckySpec, Brainsmith and LoRA notes in the README
- [`a0040c9`](https://github.com/BenediktChlopik/bun-engine/commit/a0040c9) docs: phase 1 report for a coding LoRA (issue #2)
- [`41c484c`](https://github.com/BenediktChlopik/bun-engine/commit/41c484c) docs: embeddings with Brainsmith, estimates only (issue #1)
- [`977cd4f`](https://github.com/BenediktChlopik/bun-engine/commit/977cd4f) bench: tools to measure what expert pruning could remove (issue #3)
- [`cca657d`](https://github.com/BenediktChlopik/bun-engine/commit/cca657d) docs: the Strata setup option for the card is --main
- [`a77f713`](https://github.com/BenediktChlopik/bun-engine/commit/a77f713) docs: install guide for two models on the RTX 2060 and the GTX 1660
- [`0540279`](https://github.com/BenediktChlopik/bun-engine/commit/0540279) **host: hardware pools: several models behind one address, each with its own GPUs (or a share), boards and cores**
- [`a5db2d8`](https://github.com/BenediktChlopik/bun-engine/commit/a5db2d8) docs: pure ternary Muse in the README
- [`5db5c03`](https://github.com/BenediktChlopik/bun-engine/commit/5db5c03) docs: the ternary hybrid replaces the old Muse model; download muse fetches it
- [`28a2868`](https://github.com/BenediktChlopik/bun-engine/commit/28a2868) **host: ternary Muse Glimmer files (TQ1\_0) on the GPUs**
- [`7b6272e`](https://github.com/BenediktChlopik/bun-engine/commit/7b6272e) host: run ternary GGUF models from Hugging Face through PrismML's llama.cpp fork
- [`8bc4c6c`](https://github.com/BenediktChlopik/bun-engine/commit/8bc4c6c) docs: the same speed table for Qwen4 and Muse in the README
- [`ac97445`](https://github.com/BenediktChlopik/bun-engine/commit/ac97445) chore: rename the project to bun-engine
- [`e38192d`](https://github.com/BenediktChlopik/bun-engine/commit/e38192d) docs: the repository is now called bun-engine
- [`9a28944`](https://github.com/BenediktChlopik/bun-engine/commit/9a28944) docs: plan status
- [`751eb5f`](https://github.com/BenediktChlopik/bun-engine/commit/751eb5f) bench: trunk4 makes the model variant with 4-bit matrices outside the experts
- [`ec53100`](https://github.com/BenediktChlopik/bun-engine/commit/ec53100) docs: two commands to measure Strata with two users
- [`0914f7b`](https://github.com/BenediktChlopik/bun-engine/commit/0914f7b) fpga: output block of the new core, the best 64 tokens of every position
- [`4c2b7a8`](https://github.com/BenediktChlopik/bun-engine/commit/4c2b7a8) fpga: several users in the new core's linear attention, a new chat without writing zeros
- [`7d214ca`](https://github.com/BenediktChlopik/bun-engine/commit/7d214ca) **host: Muse answers several users at once (muse --users N, serve --muse)**
- [`8bfc6b8`](https://github.com/BenediktChlopik/bun-engine/commit/8bfc6b8) docs: prioritise 3-bit quants for Qwen4 and Muse
- [`11286ca`](https://github.com/BenediktChlopik/bun-engine/commit/11286ca) docs: make LuckySpec expert pruning the first priority in the plan
- [`82545e8`](https://github.com/BenediktChlopik/bun-engine/commit/82545e8) docs: explain what each research idea does and what it would gain
- [`c43e05a`](https://github.com/BenediktChlopik/bun-engine/commit/c43e05a) fix: the server can be restarted at once on Linux; 2 MB pages from 6 GB of free memory on
- [`d0d3a32`](https://github.com/BenediktChlopik/bun-engine/commit/d0d3a32) docs: merge research ideas into main
- [`a90dd6d`](https://github.com/BenediktChlopik/bun-engine/commit/a90dd6d) docs: add research ideas from recent papers to the README
- [`c101ec6`](https://github.com/BenediktChlopik/bun-engine/commit/c101ec6) docs: window of the board server, server options on Linux
- [`6176af4`](https://github.com/BenediktChlopik/bun-engine/commit/6176af4) fix: the images of board pack can be moved or mounted into a container
- [`dc9e16a`](https://github.com/BenediktChlopik/bun-engine/commit/dc9e16a) docs: images made for the own CPU, corrected speeds for the boards' server, Linux memory notes
- [`2d4539d`](https://github.com/BenediktChlopik/bun-engine/commit/2d4539d) host: board pack / tune / rank fit the boards' server to this PC (shares for the measured CPU, experts per layer, threads)
- [`8246d08`](https://github.com/BenediktChlopik/bun-engine/commit/8246d08) host: Linux reads the n-gram rows of a token at the same time and the whole table at the start, weights in 2 MB pages, --expert-counts
- [`c23c9dc`](https://github.com/BenediktChlopik/bun-engine/commit/c23c9dc) fix: the plain ninja build and the toolchain test work on Linux
- [`9360e5b`](https://github.com/BenediktChlopik/bun-engine/commit/9360e5b) docs: short README, reference in INSTALLATION.md, roadmap in PLAN.md
- [`071d70e`](https://github.com/BenediktChlopik/bun-engine/commit/071d70e) README: compact; findings on FPGA uses and architectures, several users, Muse; two-user estimate for the new core; reports and notes
- [`865b4f4`](https://github.com/BenediktChlopik/bun-engine/commit/865b4f4) docs: Strata as the way for GPUs, large windows, what one board is good for
- [`fa38a2d`](https://github.com/BenediktChlopik/bun-engine/commit/fa38a2d) bench: speed model for Strata on RTX 2060 + GTX 1660
- [`6ee176d`](https://github.com/BenediktChlopik/bun-engine/commit/6ee176d) host: dual can use Strata as its GPU server
- [`80ce154`](https://github.com/BenediktChlopik/bun-engine/commit/80ce154) **host: Strata as a second GPU engine (setup, run, tune, check), slower cards hold experts or layers, 256K window**
- [`929c51e`](https://github.com/BenediktChlopik/bun-engine/commit/929c51e) README: tok/s expectations for writing code
- [`eb3db1d`](https://github.com/BenediktChlopik/bun-engine/commit/eb3db1d) docs: new core for 3-bit files, speed estimate from the simulated times, GPUs as helpers, updated TODO
- [`e8eaa21`](https://github.com/BenediktChlopik/bun-engine/commit/e8eaa21) docs: the real weight formats of UD-IQ3\_XXS, IQ4\_XS experts on the boards
- [`b411aaf`](https://github.com/BenediktChlopik/bun-engine/commit/b411aaf) fpga: new core, up to two GPUs can take part in the exchange (block and flag in host memory, answers into a mailbox on every board)
- [`74bdef2`](https://github.com/BenediktChlopik/bun-engine/commit/74bdef2) fpga: new core, one DDR4 interface for weights and GDN states (linear attention runs alongside the matrices), four times the read-ahead, experts that a GPU computes can be left out; test of all matrices of a layer
- [`f78a362`](https://github.com/BenediktChlopik/bun-engine/commit/f78a362) fpga: new core, twice the weights per cycle for experts, all formats of the UD-IQ3\_XXS file without loss, weights read ahead, complete expert layer
- [`dcab6df`](https://github.com/BenediktChlopik/bun-engine/commit/dcab6df) host: IQ4\_XS experts on the boards (layers 24-39 of UD-IQ3\_XXS), converted to Q4\_K
- [`9d383f6`](https://github.com/BenediktChlopik/bun-engine/commit/9d383f6) **fpga: new core computes ggml's IQ3\_XXS, IQ3\_S and IQ4\_XS directly and without loss; fix a too early release of weight words**

</details>

### 2026-12-24

- **Several GPUs** (`600fc2c`, `a7c64a1`, `1dd86f2`): a GPU pool and a cluster of local or RPC GPUs with a shared expert cache.
- **Qwen4 experts on FPGA boards** (`66d9b65`, `65c0a72`, `ed18c12`): the model runs on the GPU, routed experts on the boards, IQ3 rows split over boards and CPU.
- **Drafting** (`7cbd541`, `4b785c9`, `0a30940`): MTP, n-gram and DFlash2, with a `bench` command.
- **256K context** (`0eeae94`, `6f965bb`): defaults for large windows and `tune`.
- **Muse on the boards** (`603fc3a`) and **`dual`** (`8077566`): GPUs and boards as two servers.
- **New FPGA core started** (`f5aac5e`, `0b3e6bc`, `cd71fac`): matrix unit, state unit, exchange between boards.

<details>
<summary>All 49 commits of 2026-12-24</summary>

- [`9068438`](https://github.com/BenediktChlopik/bun-engine/commit/9068438) fpga: the probe script prints the build commands
- [`7d87645`](https://github.com/BenediktChlopik/bun-engine/commit/7d87645) docs: new core, where the DSP numbers come from
- [`e00f9dc`](https://github.com/BenediktChlopik/bun-engine/commit/e00f9dc) docs: new core, what is done, and the three measurements that decide about it
- [`e1ef367`](https://github.com/BenediktChlopik/bun-engine/commit/e1ef367) bench: measure any OpenAI-compatible server, not only llama.cpp
- [`cd71fac`](https://github.com/BenediktChlopik/bun-engine/commit/cd71fac) fpga: new core, exchange between boards, hyper-connections, activation functions, 8-bit quantizer
- [`0b3e6bc`](https://github.com/BenediktChlopik/bun-engine/commit/0b3e6bc) fpga: new core, GDN state unit with one pass over the state for 8 tokens
- [`5daafec`](https://github.com/BenediktChlopik/bun-engine/commit/5daafec) host, scripts: fast Q4\_K kernel for the CPU's rows, shared modules, measured CPU speed
- [`f5aac5e`](https://github.com/BenediktChlopik/bun-engine/commit/f5aac5e) **fpga: new core, matrix unit with 8 tokens per pass over the weights, probe for a board, board-to-board test**
- [`ad354a5`](https://github.com/BenediktChlopik/bun-engine/commit/ad354a5) docs: TODO for a new FPGA core that computes the whole model
- [`509a49d`](https://github.com/BenediktChlopik/bun-engine/commit/509a49d) docs: several users
- [`8c0a93a`](https://github.com/BenediktChlopik/bun-engine/commit/8c0a93a) **host: serve, several users with equal shares of the speed**
- [`ea75fda`](https://github.com/BenediktChlopik/bun-engine/commit/ea75fda) host: UD-IQ3 down rows to the CPU by measured speed (TRITFABRIC\_CPU\_BW); TODO gains in README
- [`e60408e`](https://github.com/BenediktChlopik/bun-engine/commit/e60408e) host, scripts: UD-IQ3 rows the bitstream accepts, CPU share for Muse, measuring tools, TODO list
- [`603fc3a`](https://github.com/BenediktChlopik/bun-engine/commit/603fc3a) **host: Muse Glimmer 1.5 30B, dense feed-forward layers on the boards**
- [`8077566`](https://github.com/BenediktChlopik/bun-engine/commit/8077566) **host: dual, GPUs and boards as two independent servers**
- [`0b86151`](https://github.com/BenediktChlopik/bun-engine/commit/0b86151) docs: 256K estimates for a fresh and a full window, ways to 40 tok/s
- [`0a30940`](https://github.com/BenediktChlopik/bun-engine/commit/0a30940) **host: DFlash2 drafting, newer engine again above 64K (it has row-list attention), bench --fill**
- [`0eeae94`](https://github.com/BenediktChlopik/bun-engine/commit/0eeae94) host: above 64K context use Bantam's engine and q4\_0 KV by default
- [`5a13fcf`](https://github.com/BenediktChlopik/bun-engine/commit/5a13fcf) docs: README for 256K context
- [`afa344a`](https://github.com/BenediktChlopik/bun-engine/commit/afa344a) docs: tune first, laptop as a third GPU, caution on the upper estimates
- [`6f965bb`](https://github.com/BenediktChlopik/bun-engine/commit/6f965bb) **bench: bin/bun-engine tune measures one setting after another and keeps the fastest**
- [`56ae3f8`](https://github.com/BenediktChlopik/bun-engine/commit/56ae3f8) host: newer engine for one GPU, draft experts on the GPU, expert cache on the main GPU only (--experts main)
- [`1cddb9b`](https://github.com/BenediktChlopik/bun-engine/commit/1cddb9b) host: fixed placement with --rpc; docs: laptop GPU as a second machine
- [`5d7083c`](https://github.com/BenediktChlopik/bun-engine/commit/5d7083c) docs: speed estimates for FPGAs next to two GPUs
- [`0846ad5`](https://github.com/BenediktChlopik/bun-engine/commit/0846ad5) **host: boards compute the expert cache misses of the main GPU (--experts misses)**
- [`479e722`](https://github.com/BenediktChlopik/bun-engine/commit/479e722) docs: compact README, speed estimates first
- [`8dff214`](https://github.com/BenediktChlopik/bun-engine/commit/8dff214) docs: README leads with the fastest setups, one table per question
- [`d3615eb`](https://github.com/BenediktChlopik/bun-engine/commit/d3615eb) docs: faster RTX 2060 + GTX 1660 setup
- [`4b785c9`](https://github.com/BenediktChlopik/bun-engine/commit/4b785c9) **host: newer llama.cpp for the GPU cluster (build-fast), n-gram + MTP drafting, bench command**
- [`a7eecf9`](https://github.com/BenediktChlopik/bun-engine/commit/a7eecf9) docs: RTX 2060 + GTX 1660 with a shared expert cache
- [`1dd86f2`](https://github.com/BenediktChlopik/bun-engine/commit/1dd86f2) host: cluster GPUs share Bantam's expert cache, draft head on the main GPU
- [`ea73aa0`](https://github.com/BenediktChlopik/bun-engine/commit/ea73aa0) docs: README shows tok/s without an FPGA
- [`e41e4e3`](https://github.com/BenediktChlopik/bun-engine/commit/e41e4e3) docs: cluster RTX 2060 + GTX 1660 + 1 FPGA
- [`a7c64a1`](https://github.com/BenediktChlopik/bun-engine/commit/a7c64a1) **host: cluster of several GPUs (local or RPC) + FPGA boards for ordinary quants**
- [`5a6afea`](https://github.com/BenediktChlopik/bun-engine/commit/5a6afea) docs: README table for 1, 2 and 3 FPGAs, --mtp
- [`7cbd541`](https://github.com/BenediktChlopik/bun-engine/commit/7cbd541) **host: MTP draft head with its experts on the boards (--mtp)**
- [`463e5ce`](https://github.com/BenediktChlopik/bun-engine/commit/463e5ce) docs: README covers the RTX 2060
- [`ed18c12`](https://github.com/BenediktChlopik/bun-engine/commit/ed18c12) **host: UD-IQ3 experts split by rows over all boards + CPU, overlapped trips; RTX 2060 driver script; calibrated speed model**
- [`3a81844`](https://github.com/BenediktChlopik/bun-engine/commit/3a81844) docs: new README, centred on this fork's changes and tok/s
- [`65c0a72`](https://github.com/BenediktChlopik/bun-engine/commit/65c0a72) **host: UD-IQ3\_XXS experts on the boards' Q4\_K engine (conversion, board driver, layer selection, tests, docs)**
- [`66d9b65`](https://github.com/BenediktChlopik/bun-engine/commit/66d9b65) **host: Bantam on the GPU, routed experts on the FPGAs (external ggml backend, submodule, launcher, tests, docs)**
- [`1623435`](https://github.com/BenediktChlopik/bun-engine/commit/1623435) docs: README updates section
- [`22cfb75`](https://github.com/BenediktChlopik/bun-engine/commit/22cfb75) docs: rewrite README for the Linux port; keep the upstream README
- [`90204ab`](https://github.com/BenediktChlopik/bun-engine/commit/90204ab) Dockerfile and INSTALLATION.md Docker chapter
- [`f85fb83`](https://github.com/BenediktChlopik/bun-engine/commit/f85fb83) GPU-only auto-balance: measure host and GPU at start-up, per-matrix latency scaling, tests, docs
- [`9910fd9`](https://github.com/BenediktChlopik/bun-engine/commit/9910fd9) GPU-only mode (--gpu without --fpga, BACKEND=gpu), balance defaults and stats, docs
- [`9f728ab`](https://github.com/BenediktChlopik/bun-engine/commit/9f728ab) docs: INSTALLATION.md (Linux, for AI agents), update linux.md
- [`19b3a01`](https://github.com/BenediktChlopik/bun-engine/commit/19b3a01) GPU pool: IQ3\_XXS (GPU-only), GPU-heavy split preset, 256K StateCache test, docs
- [`600fc2c`](https://github.com/BenediktChlopik/bun-engine/commit/600fc2c) **GPU in the accelerator pool: weighted shards, CudaBackend (untested on hardware), --gpu, pack --gpu-weight, tests, docs**

</details>

### 2026-12-23

- **Start** (`06ae62a`): Linux port of TritFabric.
- **Several FPGA cards** (`42792da`).

<details>
<summary>All 2 commits of 2026-12-23</summary>

- [`42792da`](https://github.com/BenediktChlopik/bun-engine/commit/42792da) **Multi-card (N FPGA) support: packer shards, MultiAcceleratorBackend, --fpga-cards, pack --cards, tests, docs**
- [`06ae62a`](https://github.com/BenediktChlopik/bun-engine/commit/06ae62a) **TritFabric Linux port (based on flufy3d/TritFabric 226e6eb)** (by Benedikt Chlopik)

</details>

</details>

## 📚 More

- [Install step by step](#-installation)
- [`bun-engine`: start, stop, status](#bun-engine-start-stop-status-and-a-web-page) · [dashboard and command line guide](#-dashboard-and-command-line)
- [What the FPGAs are good for](#what-the-fpgas-are-good-for)
- [A coding LoRA: train, load, compare](docs/lora.md)
- [Several users](#several-users)
- [Measuring protocol](docs/benchmarking.md) · [Muse on Strata](docs/muse.md#muse-on-strata) · [boards: emergency stop](docs/bantam.md#emergency-stop)
- [Roadmap](#-plan) · [new FPGA core](#new-fpga-core-the-whole-model-on-the-boards)
- Notes: [LuckySpec](research_notes/luckyspec/README.md) · [embeddings with Brainsmith](research_notes/brainsmith/README.md) · [coding LoRA](research_notes/fable5_lora/README.md)
- [How it works](#how-it-works) · [tests](#tests) · [problems](#problems)

Built on [TritFabric](https://github.com/flufy3d/TritFabric), [Bantam](https://github.com/mohamed-rabee3/bantam) and
[Strata](https://github.com/Niko1221/Strata). [MIT](LICENSE). Code taken from others keeps its license next to the patches.

> Uses RustingStrata by Vasyl Trefilov.

Earlier commits contain its source under its own license; the idea behind Strata patch 07 comes from there.
