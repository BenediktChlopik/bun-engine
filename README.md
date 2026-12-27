# ⚡ bun-engine

![bun-engine: one API, one pool per model, optional FPGA boards](docs/media/repo-banner.png)

**Qwen4-35B and Muse Glimmer 30B on one consumer graphics card.** Old Microsoft FPGA boards are an optional extra.

**Main models:** [Qwen4-35B-A3B as UD-IQ3_XXS (3-bit) and Muse Glimmer 30B with ternary weights](docs/decisions/0008-three-bit-first.md).

Set up for one PC ([issue #5](https://github.com/BenediktChlopik/bun-engine/issues/5)): **NixOS 25.05, Ryzen 7 5800X, 16 GB RAM, GTX 1660 6 GB
(sometimes an RTX 2060), no FPGA board**. An RTX 3060 and up to four FPGA 1768 boards work as well ([their speeds](INSTALLATION.md#speed-estimates-with-a-256k-window-toks)).

> ⚠️ We have tested only in simulation. One [user's GTX 1660 measurement](https://github.com/BenediktChlopik/bun-engine/issues/23) exists; other speeds are estimates.

## ✅ Implemented

<details>
<summary><b>What is built and what is open</b></summary>

A ticked box means the code is on `main`. **It does not mean it was run for real:** no model has answered on a GPU or board yet.

- [x] Qwen4-35B (UD-IQ3_XXS) on Strata: `strata setup`, `run`, `tune`, `check`
- [x] Muse Glimmer 30B on llama.cpp for one 12 GB card, with `muse --fast` and `--kv-host`
- [x] Muse (3-bit or Q4_K) also on Strata, to compare: `strata setup --muse`, `muse --strata` ([how](docs/muse.md#muse-on-strata))
- [x] Faster drafting for Muse: from files and earlier requests, and draft length by confidence ([#7](https://github.com/BenediktChlopik/bun-engine/issues/7))
- [x] `bun-engine`: command line tool, [dashboard](#-dashboard-and-command-line) and [pool](#-several-models-the-pool), with several Qwen4 side by side
- [x] One command line: `bin/bun-engine` took over everything `scripts/bantam.sh` did (same names, `model` is now `split-model`); tried with stand-ins, not on a card
- [x] `embed` (embeddings on the CPU) and `measure muse|qwen` (one report of all measuring steps)
- [x] `speak`: text to speech with NeuTTS Mini 1 on the CPU ([how](INSTALLATION.md#speech-text-to-speech), [#19](https://github.com/BenediktChlopik/bun-engine/issues/19))
- [x] `lora`: tools to check, convert and load a coding adapter, not yet run with the real one ([#2](https://github.com/BenediktChlopik/bun-engine/issues/2))
- [x] `strata build` and the measuring tools for LuckySpec ([#3](https://github.com/BenediktChlopik/bun-engine/issues/3))
- [x] StepJEPA prototype: tried, no better than answering directly ([#4](https://github.com/BenediktChlopik/bun-engine/issues/4))
- [x] Parts of Strata forks for the RTX 3060: three kernels, a second Muse engine, `pool mode per-card|bundled` ([how](INSTALLATION.md#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060))
- [x] For the GTX 1660 and RTX 2060, as switches on Strata, not yet run on a card: prompt attention in fp16 (`STRATA_PA_F16=1`)
  and [DraftBridge](https://arxiv.org/abs/2612.23924) (`STRATA_DRAFTBRIDGE=1`, [#22](https://github.com/BenediktChlopik/bun-engine/issues/22))
- [x] `hardware`: names what slows this PC down (PCIe, RAM, cooling, disk), without root ([`bin/bun-engine hardware`](scripts/hardware.py))
- [x] A [measuring protocol](docs/benchmarking.md): texts, window sizes, warm-up, repeats, one command per run
- [x] Boards stop cleanly when one fails or gets too hot, instead of answering wrongly ([how](docs/bantam.md#emergency-stop); simulated boards only)
- [x] Boards: time per layer as CSV (`BUN_ENGINE_TRACE`), `tune` picks `--miss-share` by measuring, experts used together can
      [share a matrix](docs/bantam.md#router-traces-and-the-cache-simulator) (`expert_groups.py`; gain not measured)

What is open: [the plan](#-plan).

</details>

## 📋 Plan

<details>
<summary><b>Open work, in order</b></summary>

Open work only. What is finished is described in the this README, [INSTALLATION.md](INSTALLATION.md) and [docs](docs/). All tok/s are
estimates unless marked as measured.

**Target PC: NixOS, GTX 1660 6 GB (sometimes an RTX 2060), 16 GB RAM.** 3-bit models only ([ADR 0008](docs/decisions/0008-three-bit-first.md)).
Steps that need an RTX 3060 or more RAM are at the end. The 1660 has no tensor cores.
**Use:** coding and agents, general chat, long contexts up to 256K.
**Measured there so far:** nothing. No model has answered on the target PC yet.

**Order** (first: more tok/s on the 1660, then one binary and one command line):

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

The [FPGA boards](#fpga-boards-optional) are optional. Also here: [papers and their state](#papers-and-their-state),
[built, never run for real](#built-never-run-for-real) and [open issues](#open-issues-not-yet-in-the-order).

### 1. More tok/s on the GTX 1660

**Goal:** the fastest engine and settings for Qwen4 UD-IQ3_XXS, then Muse in 3 bit, on the 1660 alone and with the 2060.

Measured by gredo11dev on a GTX 1660 with 31 GiB of RAM on 27 December ([#23](https://github.com/BenediktChlopik/bun-engine/issues/23),
not repeated here; Qwen4 UD-IQ3_XXS, 256K window):

| engine | writes, tok/s | reads the prompt, tok/s |
|---|---|---|
| `strata setup` (ready-made Strata 0.2.44) | about 32-34 | about 137 |
| RustingStrata 1.9.0 (no longer in this repository) | 28-32 | 343-366 |

So writing is level and **reading the prompt is the gap**.

- [ ] **Prompt reading without tensor-core instructions** (Strata patch 08, after RustingStrata): `strata build`, then `strata run --own`;
      compare with `STRATA_TU11X_MMA=0 bin/bun-engine strata build`. Compiled for this card and checked on the CPU, never run on a GPU.
- [ ] **Baseline:** `strata setup`, `strata tune`, `measure qwen`. `tune` tries `STRATA_PROMPT_ATTN_OLD=1` with the ready-made engine; patches
      06 and 07 are only in our own build (`strata build`, then `strata tune --own`).
- [ ] **DraftBridge** (Strata patch 06) on and off: faster, and the same answers?
- [ ] **DFlash2** against MTP drafts.
- [ ] **llama.cpp with tandem.cpp's changes** (`tandem-server`, [patches](patches/llama.cpp)) against Strata: same model file and prompts. Never run on a GPU.

#### A third engine from the best parts of both

Asked for on 27 December 2026. Chosen: **measure first, then move single parts.** A third program that links kernels from Strata and from
llama.cpp is possible in principle, but the two keep weights, experts and the chat cache in their own layouts and promise no stable interface
for single kernels, so an update of either could break it. Instead both stay whole and updatable:

- [ ] Time each phase on the 1660 in both engines: loading, reading the prompt, fetching experts (RAM, SSD, upload), expert multiplication,
      attention, drafting.
- [ ] `start` picks the faster engine for each model and card; `status` says which.
- [ ] Where one part of the slower engine is clearly faster, port only that part to the faster one as its own patch. Keep it if the total gets
      faster and the answers stay the same.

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

Six exist today on top of the Python tool; `pool` is still the old words.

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
| `strata`, `muse`, `run`, `cluster`, `ternary`, `embed`, `speak`, `host`, `serve`, `dual` | `start MODEL` |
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
| Bantam's llama.cpp (FPGA boards) | linked in with its names hidden, or left out (decision C) |
| the Strata engine and its Python server | the engine linked in; the server: decision A |
| the FPGA plugin and the programs from `host/` | linked in, behind `start`, `get` and `bench` |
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
| Bantam | `BenediktChlopik/bantam` | none |

`scripts/update_engine.py NAME` moves an engine to a newer version, builds and tests, and changes nothing if a patch no longer fits. A GitHub job
does the same every day and opens a pull request; `main` changes only when you merge it. The tests run on tiny models **without a GPU**, so try a
new version on the card before merging. The planned flake has to set `inputs.self.submodules = true`.

#### To decide

- **A. Strata's server** is Python. Put a Python interpreter into the binary (small work, updates stay easy; recommended) or rewrite it (large, and
  every update must be ported).
- **B. Muse engine:** llama.cpp or Strata (`strata setup --muse`). Decide by measuring both.
- **C. FPGA and AitherZeal code.** The target PC has no board and AitherZeal needs 32 GB: leaving it out makes the work much smaller.

#### Steps

- [ ] **0. Measure** (section 1).
- [x] **1. Engines as git submodules with patches**, one llama.cpp and one Strata; RustingStrata removed.
- [x] **2. The 6 commands on today's Python.** The old words keep working and print the new form. Tested with stand-ins only, never on a card.
      Not as above yet: the web page is still on port 8090 (`start` without MODEL), two chat models at once answer on the pool's port,
      `start` has no `--users`, `--keys` or `--lora`, `--fast` is Muse's only, and `get` has no `aitherzeal`.
- [ ] **3. `pool` as the 7th command** (medium), everything of `pool` and `model`, tested against stand-ins, then on the two cards.
      The commands are built and pass the stand-in tests; open is the run on the cards. `pool add` takes `embed`, `speak` and `aitherzeal` not yet
      (they start alone with `start`). The old `pool add NAME --gpus` for a group of cards is now `pool group`.
- [ ] **4. Link test** (small): llama.cpp and Strata with CUDA in one binary.
- [ ] **5. The binary** (large): the 7 commands, the web page inside; what is not ported yet still calls the scripts.
- [ ] **6. Link the rest in** (large), delete the Python command line and the old build steps, update the docs.

**Done when** `nix build` on the target PC gives one file and `bun-engine get qwen && bun-engine start qwen` answers with no second program.

### 3. Qwen4 with Strata, for coding

Strata is installed ready-made ([steps](INSTALLATION.md#7a-nvidia-gpus-with-strata-recommended-for-gpus)). It has not run on this PC.

- [ ] `strata setup`, `strata run`, `strata tune`, then `bin/bun-engine measure qwen` (also behind a long prompt and 2 requests at once) and send
      back `runs/measure/qwen.md`. Two at once mainly shortens waiting: on a similar model and a 12 GB card others got little more total speed than
      one at a time with drafts (0.99-1.15x, [source](https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md)).
- [ ] `strata lookup build`, then `strata lookup replay` on your own sessions and `measure qwen --lookup /your/project`.
- [ ] DFlash2 acceptance and tok/s.
- [ ] Swapping on the real card: both models in the pool ([commands](INSTALLATION.md#add-load-unload-and-swap-models-while-the-pool-runs)),
      `bin/bun-engine pool switch` in both directions and the same from `bin/bun-engine web`. Is the video memory free in time, and does Strata end with
      everything it started? Only tried with stand-ins and a tiny model.

Strata forks, on an RTX 3060 ([how](INSTALLATION.md#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060)):

- [ ] `strata tune --own`: are the fork kernels faster, and the answers the same?
- [ ] First run of `muse --glimmer15`: does 256K fit, how fast is it?

### 4. LuckySpec: expert pruning in Strata

**Goal:** faster coding and agent work, by loading fewer experts while Strata checks drafted tokens. Small changes in the output are accepted, so it is
**opt-in and off by default**. The [tools to measure](research_notes/luckyspec/README.md) are built and tested without a GPU. Nothing measured, no engine change.

**Source:** [LuckySpec](https://arxiv.org/abs/2612.19204). Its authors report +5.9-12.3 % decode on Qwen4-35B-A3B in Strata with about 43 % fewer distinct experts per check,
and accuracy close to unpruned (HumanEval 89.0 against 90.2 %, GSM8K 96 against 97 %). They used a 24 GB L4, the Q4_K_M file and a distilled draft model. Here many
experts of UD-IQ3_XXS are computed on the CPU or uploaded, so the gain can be larger, smaller or none. For that case the paper has a variant that weighs whether
an expert is already in VRAM (CoPrune-Cost).

- [ ] **1. Build Strata from source.** `bin/bun-engine strata build` compiles the pinned source unchanged, beside the installed engine
      (`strata run --own`); it compiles with CUDA 12.8 for the 3060, not run on a GPU. Open: run it on the PC, then `measure qwen` (line "strata, our build"). **Goal:** as fast as the ready-made one.
- [ ] **2. Baseline.** `strata tune`, then `bench --runs 5 --json`, plus a fixed set of our own coding tasks. Note tok/s, accepted drafts and distinct experts per check.
      `strata tune` already tries `STRATA_SPEC_COST` (draft length follows cost), so measure with the tuned setting.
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

- [ ] `bin/bun-engine download embed`, then `bin/bun-engine embed` ([steps](INSTALLATION.md#embeddings-for-search-in-your-own-files)) serves
      Qwen3-Embedding-0.6B. Tried with a small stand-in model only: run it with the real one.

### 7. Speech

The [server](INSTALLATION.md#speech-text-to-speech) for NeuTTS Mini 1 is built and tested with stand-ins ([issue #19](https://github.com/BenediktChlopik/bun-engine/issues/19)).
It has not run with the model.

- [ ] Accept the model's terms, read its licence, `speak setup`, `download neutts`, `bun-engine start speak` on the PC (NixOS): does German sound right?
- [ ] `speak measure`: time to the first audio, speed, memory. Then `bench` alone and during `speak measure --repeat 20`: what does it cost the chat model?

### 8. StepJEPA

**Question:** does StepJEPA (latent step-by-step reasoning with a JEPA transition loss, arXiv 2611.40377) beat chain-of-thought (CoT) on a dense 30B model?
Feasibility and effect only, no engine integration.

**So far:** a prototype on a small model of our own, with its own toy tasks. In the [first run](research_notes/stepjepa/README.md#first-run) (1 seed) StepJEPA
did no better than answering directly, and chain-of-thought is far ahead. Without the JEPA loss it did worse still. No sign of an advantage yet. The paper's results come from models of 19M to 164M parameters.

- [ ] Longer runs on the small model (better on a GPU), 3 seeds, with the ablation without the JEPA loss (`nojepa`; 1 seed is done).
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

The file that leads (11.7 GB, `download muse`, `CARDS=0`, [steps](INSTALLATION.md#muse-ternary-on-one-rtx-3060-12-gb-the-main-path-for-muse)). By llama.cpp's
estimate, with 11,900 MiB free it sits on the card whole up to a 196,608 context; at 256K 3 layers run from RAM, which is accepted (8 layers with
11,300 MiB free, as with a desktop on the card). At 16K it needs 11,125 MiB free to sit on the card whole.

- [ ] **First run:** check the free memory (`nvidia-smi --query-gpu=memory.free --format=csv`), `download muse`, `muse --ctx 16384 --dry-run`
      (expect 0 layers on the CPU), then `muse --ctx 16384` (or `bin/bun-engine start muse --ctx 16384`, in the background). Are the answers usable?
- [ ] **Measure:** `bin/bun-engine measure muse`, then send back `runs/measure/muse.md`. It runs 16K to 256K, at 256K with and without
      [`--kv-host`](docs/muse.md#--kv-host-the-big-part-of-the-kv-cache-in-ram) (every layer then stays on the card, but the CPU computes the full
      attention; issue #5 still waits for this run), and keeps three sample answers.
- [ ] **Compare with 3-bit and with drafting from files:** `download muse-fast` and `download muse-iq3` first, then `measure muse` also covers
      [`--fast`](docs/muse.md#--fast-drafting-with-a-small-model), without the draft model, other `DFLASH_N`,
      [`--draft-alpha`](docs/muse.md#--draft-alpha-draft-length-by-confidence) and IQ3_XXS with and without `--no-ngram`. Add `--lookup /your/project`
      for [drafts from files](docs/muse.md#--lookup-drafts-from-files-and-earlier-requests).

### 10. Muse through Strata

**Goal: in the future Muse runs through Strata**, as Qwen4 does; today it runs through llama.cpp. llama.cpp stays the Muse path until Strata is at
least as good. `strata setup --muse` and `muse --strata` are there ([docs](docs/muse.md#muse-on-strata)); nothing of it has run on a card.

- The engine is ready-made (`strata-glimmer` 0.1.94, CUDA 12 and 13). By Strata's estimate a 12 GB card with 16 GB of RAM runs it, with part of the
  file in RAM.
- It reads the IQ3_XXS file of `download muse-fast` and Meta's Q4_K, **not the ternary files**. So the ternary hybrid stays on llama.cpp.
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

### Papers and their state

The list with explanations is under [Research ideas](#-research-ideas-december-2026). Nothing here was measured on a GPU.

| Paper | Issue | State |
|---|---|---|
| AgSpec-style lookup drafting | [#7](https://github.com/BenediktChlopik/bun-engine/issues/7) | built: `muse --lookup`, `strata lookup` |
| LibraSpec | #7 | built for Muse (llama.cpp patch, `--draft-alpha`) |
| DraftBridge | [#22](https://github.com/BenediktChlopik/bun-engine/issues/22) | in Strata (patch 06), off by default; not for Muse |
| SpecFit | #22 | not built (was in RustingStrata only) |
| LuckySpec | [#3](https://github.com/BenediktChlopik/bun-engine/issues/3) | measuring tools built, engine change open (section 4) |
| StepJEPA | [#4](https://github.com/BenediktChlopik/bun-engine/issues/4) | prototype tried, no advantage (section 8) |
| HybridSpec, XGrammar-2, HiState, BigRabbit | none | not built |

### Built, never run for real

On `main`, without a step above. None of this has run with the real files on a GPU.

- [ ] **Muse image input:** `muse --mmproj FILE` is not tested.
- [ ] **Muse with several users:** `muse --users N` was checked with a tiny model and simulated boards only ([docs](docs/muse.md#several-users)).
- [ ] **Muse with Meta's draft file:** `download muse-dflash`, then `muse --dflash`. Drafting with a plain DFlash file was fixed (`73db222`), but
      not checked with this one.
- [ ] **An adapter of our own:** `lora prepare` and `lora train` ([docs](docs/lora.md)) were tried with a tiny model; no adapter has been trained.
      Never on the FABLE-5 traces.
- [ ] **Other ternary models:** `bin/bun-engine ternary` ([docs](docs/ternary.md)) is not tested with a released model, the CUDA kernels or a real
      download.
- [ ] **Docker images** ([steps](INSTALLATION.md#11-docker-linux-host-only)): written, never built. They hold `host/`, the AitherZeal path, which
      needs more RAM than this PC has.
- [ ] **GPU backend of `host/`** (`BUN_ENGINE_CUDA=ON`, [docs](docs/gpu-pool.md)): the docs say it was never compiled with nvcc. AitherZeal only, too.
- [ ] **llama.cpp with tandem.cpp's changes** and **Strata patches 06 and 07:** compile checked only, never run on a GPU.

### Open issues, not yet in the order

Speed figures in these issues are estimates or were reported by others; none was measured here. Ask before downloading models.
[#5](https://github.com/BenediktChlopik/bun-engine/issues/5), about IQ3_XXS on this PC, is open too; no model has answered there yet.

**RustingStrata** ([#21](https://github.com/BenediktChlopik/bun-engine/issues/21), still open): the engine was removed from the repository. Its DraftBridge is now
Strata patch 06. Close the issue or turn it into "more tok/s on the 1660" (section 1).

**256K on a 6 GB card** ([#16](https://github.com/BenediktChlopik/bun-engine/issues/16)):

- [ ] Qwen4: `strata setup --ctx 262144`, `strata tune`, `measure qwen` with RAM and swap.
- [ ] Muse (#17, closed): `muse --ctx 262144 --dry-run`; does it load within 16 GB of RAM? With and without `--kv-host`.

**Faster engines for an RTX 3060** ([#11](https://github.com/BenediktChlopik/bun-engine/issues/11), later). Read source and install scripts first:

- [ ] [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) from a pinned tag against upstream Strata, same prompts and card.

**Music**

- [ ] **ACE Music v1 Flash**, songs from text ([#18](https://github.com/BenediktChlopik/bun-engine/issues/18)): read licence and install script, try `acemusic` with vLLM on NixOS, measure on the PC, add it
      to `bin/bun-engine`. Nothing tried.

### FPGA boards (optional)

- [ ] **Muse ternary on the boards:** today they take only Q4_K layers. Open: repack TQ1_0 to PTQ1_0 at upload (not verified).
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
  [Design](fpga/rtl/nc/README.md#several-users); the linear attention takes several users (simulated), the rest comes with the sequencer.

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

The [speed model and design](fpga/rtl/nc/README.md) exist and most blocks are simulated. Open steps (the numbers are referred to elsewhere):

- [ ] **0. Compare first:** `bin/bun-engine strata run`, then `bin/bun-engine bench`. If that is already fast enough, stop here
  ([how](INSTALLATION.md#before-the-new-fpga-core-three-measurements)).
- [ ] **2. Probe bitstream** for one board: 8 tokens per pass over the weights. **Goal:** at least 30 GB/s with IQ3_XXS. Built and simulated (all formats bit-exact, 37 GB/s
  at 200 MHz); left: a Quartus build and a board.
- [ ] **3. Board-to-board exchange** without the CPU in between. **Goal:** below 10 us. The test works with today's bitstream and two boards:
  `build-linux/nc_probe --p2p`.
- [ ] **4. The missing blocks** in simulation, each checked against a reference:
  - [ ] sparse attention, sequencer with its compiler and the weight packer, second PCIe window in the shell
  - [ ] in the linear attention: convolution, norm of q and k, gated output norm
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
- [ ] 018: record router traces on the real model and see what `scripts/expert_groups.py` saves ([how](docs/bantam.md#router-traces-and-the-cache-simulator)).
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
How the llama.cpp estimates are calculated: `scripts/estimate_tps.py`.

</details>

### Tests

With random-weight models of the real shape, simulated boards and CPU processes as GPUs, the output matches plain llama.cpp or the original engine
(all tokens, or up to a near tie). `build-fast` compiles on the target PC; Strata compiles for these cards but has not run.
**Not tested:** running on CUDA, real boards, accepted `--mtp` guesses, a real network.

```bash
for t in tune users bench measure embed spec_matrix cache_sim dual strata lookup board luckyspec muse_plan pools cli lora stepjepa speak glimmer15 hardware expert_groups; do python3 tests/bantam/${t}_check.py; done   # no model, GPU or board
python3 tests/engines_check.py && python3 tests/update_engine_check.py   # submodules, patches, the update script
python3 tests/bantam/muse_draft_check.py --bin /path/llama.cpp/build/bin --work /tmp/muse-draft   # muse --draft-alpha and --lookup, tiny models (build-fast engine, numpy)
python3 tests/bantam/iq3_kernel_check.py   # the faster IQ3 kernel against llama.cpp's own (needs the llama.cpp sources of build-fast)
python3 tests/bantam/lora_check.py --llama /path/llama.cpp   # the whole LoRA chain with a tiny model: needs a built llama.cpp, torch, transformers, peft, trl
```

</details>

## 🆕 Updates

<details>
<summary><b>What changed, newest first</b></summary>

Newest first: highlights per day, and every commit of this repository in the fold-outs, main features in bold (up to `d5a1be8`, newer ones in the [commit history](https://github.com/BenediktChlopik/bun-engine/commits/main)). Speeds are estimates unless marked measured; the line "not measured" means no commit ran it on a GPU.

### 2026-12-27

- **Prompt reading on a GTX 16** (Strata patch 08): a GTX 1660 has no tensor cores; with this option the prompt kernels do that math on the normal
  cores, the trick that made RustingStrata read prompts faster (137 against 343-366 tok/s [measured by a user](https://github.com/BenediktChlopik/bun-engine/issues/23)).
  `strata build` turns it on for a GTX 16; use `strata run --own`. Uses RustingStrata by Vasyl Trefilov. **Not run on a card, speed unknown.**
- **tandem.cpp in llama.cpp** (`4920558`): patches 11-14, off unless you start `tandem-server`; `bin/bun-engine tandem MODEL.gguf` compares both.
  On a tiny model on the CPU both gave the same answers. **Not run on a GPU.**
- **Engine versions stay put** (`b349c5c`, `768a45c`): `strata setup` takes the engine of the recorded release only; the guide has the
  [versions and the way back](INSTALLATION.md#recorded-versions-27-december-2026).
- **Engines update with git** (`7d75745`, `c93a896`, `d5a1be8`): llama.cpp, Strata and Bantam are submodules, our changes are patch files,
  `scripts/update_engine.py` moves an engine to a newer version and a daily GitHub job offers it as a pull request. The job has never run.
- **Six commands** (`ada23ef`): `status`, `get`, `start`, `stop`, `logs` and `bench`. Tried with stand-ins only.
- **One RTX 3060 alone** is now an answer in both questionnaires, with its own list of forks to test.
- **`pool` is the 7th command:** it took over `model` (`pool add|load|unload|swap|remove`); card groups are now `pool group` and `pool ungroup`. The old words still work. Tried with stand-ins only.
- **Plan** (`63ab68a`, `a35ec07`): the GTX 1660 comes first, `pool` becomes the 7th command, and parts move between the engines only after measuring.
- **RustingStrata removed**: the repository now has two engines, Strata and llama.cpp. What it had for this PC lives on as Strata patches 06 and 07; the `rusting` commands below are gone. **Not run on a card.**
- **One command line** (`f580730`): `bin/bun-engine` took over everything `scripts/bantam.sh` did, and the script is gone. Same names, only `model` is now `split-model`; `start` also takes `bantam`, `cluster`, `ternary` and `host` ([guide](#-dashboard-and-command-line)). Compared with the old script using stand-ins, **not run on a card**.
- **RustingStrata drafting** (`a8b4808`, `612b8b6`): `rusting run --bridge` (DraftBridge) and `--specfit` (SpecFit's draft length), both off unless asked. **Not measured**; a first version from the same morning had no effect with `--fast` and was replaced.
- **`measure rusting`** (`a3e8288`): these settings on one card in one report.
- **`rusting tune` and `rusting run --fast`** (`2afc017`, `77464e9`): tune tries settings on your PC; `--fast` uses a smaller KV cache and drafts from the context, so answers can differ slightly. **Not measured.**
- **GTX 1660 is the target card** (`a1b592a`, `7f43cce`), sometimes an RTX 2060: the [install guide](INSTALLATION.md#1-qwen4-on-a-gtx-1660-16-gb-ram-256k-window) leads with it.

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
- **Parts of Strata forks** (`d5df7e6`, `b474f4c`): three kernels in `strata build`, and a second Muse engine, `muse --glimmer15`, both for the RTX 3060 ([how](INSTALLATION.md#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060)). Built, **not run on a card**; the speed gain is unknown.
- **Two pool modes** (`2735604`): `bun-engine pool mode per-card` gives each model a card, `bundled` gives one model all cards.
- **Boards, safety and measuring** (not run on a GPU or a real board): boards [stop on a fault or above 90 C](docs/bantam.md#emergency-stop), time per
  layer as CSV, a new `hardware` command, a [measuring protocol](docs/benchmarking.md), `tune` picks `--miss-share`, and experts used together can share a
  matrix. With a random-weight model and a simulated board, every mode of `cluster` (also two users and `--mtp`) passed through llama.cpp.
- **Muse on Strata** (`strata setup --muse`, `muse --strata`): the 3-bit or Q4_K file on Strata, to [compare](docs/muse.md#muse-on-strata) with llama.cpp. **Not run on a card.**
- **Text to speech** (`c5c864b`): `bun-engine start speak` serves [NeuTTS Mini 1](INSTALLATION.md#speech-text-to-speech) on the CPU with an OpenAI-compatible API, on this PC only. Tried with stand-ins, **not yet with the model**.
- **Implemented and open** (`5f482e0`): a [checklist](#-implemented) of what is built and what is still to do.
- **An RTX 2060 or GTX 1660 alone at 256K** (`c0885e0`, `cf8dc9c`): on a card of 8 GB or less `strata tune` keeps less of the window on the card. The [guide](INSTALLATION.md#each-card-alone-at-256k-tune-and-measure) has the tune and measure steps per card. **Not run on a GPU.**
- **`measure qwen`** (`de2e064`): the report shows the most RAM and swap in use, and also tries the window in 4 bits. **Nothing measured on a card yet.**
- **Plan** (`040ddb1`, `eccdd2d`): Muse through Strata, and a [model above 100B on three cards](#11-a-100b-model-on-three-cards) with 256K and 2 connections. Nothing built yet.
- **Install guide on the tool** (`0bf45b8`): the [guide](INSTALLATION.md#bun-engine-start-stop-status-and-a-web-page) starts, stops and checks the Muse, Qwen4, embedding and pool servers with `bin/bun-engine`.
- **256K window on 16 GB of RAM** (`069dcc5`): the [install guide](INSTALLATION.md#1-qwen4-on-a-gtx-1660-16-gb-ram-256k-window) for Qwen4 offloads to the SSD instead of asking for a smaller window or more RAM. **Not run on real hardware.**
- **Fix** (`45e11a1`): with a 64K window `strata tune` skipped all its long-prompt tries.
- **Strata on a GTX 1660** (`99a300b`): `strata tune` tries settings for a card without tensor cores, and keeps exact ones that only read prompts faster ([notes](INSTALLATION.md#a-gtx-1660-computes-the-model)). **Not run on a GPU.**
- **Several Qwen4 in the pool** (`b189c8b`): [copies](#-several-models-the-pool) share one loaded model, or each card gets its own; `bun-engine model use` and **Run these** pick which run. Tried with stand-ins, **not on a card**.
- **`bun-engine`** (`83e7e72`): `start`, `stop`, `status` and `logs` for muse, qwen, embed and the pool, in the background ([commands](INSTALLATION.md#bun-engine-start-stop-status-and-a-web-page)). Tried with stand-ins and a tiny model on the CPU, **not on a card**.
- **[Web page](#-dashboard-and-command-line)** (`83e7e72`): `bun-engine web`, a dark page with the same commands, reachable from this PC only and protected by a key in its link.
- **The web page follows the tool** (`69d8637`): it is built from the command table of `bun-engine`, so new commands, options and servers appear by themselves, also while it runs.
- **Models in the running pool** (`92af83c`): `bun-engine model add|load|unload|switch`; the other models keep running. With one card, `switch` swaps Muse and Qwen4 (**not tried with the real models**).
- **Muse setup fixes** (`4fb643c`, `ee7eed0`, `850b021`, `fa5925c`): the planner tries `--ub 32` before it leaves a layer off the card, a set `MUSE_MODEL` is announced, and two fixes for the model downloads (one for NixOS).
- **Coding adapter** (`c6ac530`): `lora` reads the DeepSeek adapter as published.
- **Coding tasks** (`8889bb1`): small tasks to compare a model with and without its adapter.
- **Plan** (`71f8112`): [the plan](#-plan) lists open work only, the Muse ternary hybrid on the 3060 first.
- **Papers** (`66a0ac6`): popular new inference engine papers, with a click-through [questionnaire](#-questionnaire-which-paper-fits-you) below.
- **`measure muse|qwen`** (`a8bb37f`): every measuring step of [the plan](#-plan) in one command, with one report to send back. **Nothing measured on a card yet.**
- **`strata build`, `strata run --own`** (`9cac2e2`): the pinned Strata compiled unchanged, beside the installed engine (LuckySpec step 1). Compiles with CUDA 12.8, **never run on a GPU**.
- **`embed`** (`04ea783`): [embeddings](INSTALLATION.md#embeddings-for-search-in-your-own-files) with Qwen3-Embedding-0.6B on the CPU (`download embed`). Tried with a stand-in model only.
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

## Speed summary (current estimates)

<details open>
<summary><b>Estimated tok/s per setup</b></summary>

| Setup | Chat tok/s | Code tok/s | Status |
|---|---:|---:|---|
| **Qwen4-35B-A3B, UD-IQ3_XXS, Strata, 256K, GTX 1660 alone** | **34-48** | **42-60** | estimate, 30-43 / 37-54 with a full window |
| Qwen4-35B-A3B, UD-IQ3_XXS, Strata, 256K, RTX 2060 alone | 43-62 | 54-77 | estimate |
| Qwen4-35B-A3B, UD-IQ3_XXS, Strata, 256K, RTX 2060 + GTX 1660 | 55-79 | 69-98 | estimate |
| Qwen4-35B-A3B, UD-IQ3_XXS, Strata, 256K, RTX 3060 alone | 54-77 | 67-96 | estimate |
| Muse Glimmer 30B, ternary hybrid, 16K, no drafting | 22-23 | 22-23 | estimate |
| Muse Glimmer 30B, pure ternary | ~34 | ~34 | estimate |
| Muse 3-bit IQ3_XXS, one RTX 3060 | 21 | 146-202 (code rewrite, greedy, repeated text) | reported by 0xVirlx, not our build |
| Muse `--fast` (draft + IQ3_XXS, one 12 GB card) | — | — | not measured |
| Muse `--kv-host` at 256K | — | — | not measured |

**GTX 1660:** nothing is measured on our PC, and the estimates assume enough RAM; with 16 GB expect less. A [user measured](https://github.com/BenediktChlopik/bun-engine/issues/23) 32-34 tok/s
writing and about 137 tok/s reading with this file and Strata (31 GiB RAM). Also known are figures
[reported by RustingStrata's testers](https://github.com/BenediktChlopik/bun-engine/blob/151837594e5508f46c89f0c30aa9cefa87aabdcd/third_party/rustingstrata/docs/SUPPORTED_GPUS.md) on a **GTX 1660 SUPER** with another engine, a smaller
file (Qwen4 UD-IQ2_XXS) and 32 GB of RAM: **46.8 tok/s**, and **54.1 tok/s** with `--mtp 1`. Do not compare them with the rows above.

Source for the Qwen4 and Muse rows: [All speed tables](INSTALLATION.md#speed-estimates-with-a-256k-window-toks) · [Muse details](docs/muse.md#expected-speed).

</details>

## 🚀 Speed

<details>
<summary><b>Estimates for one RTX 3060</b></summary>

On one RTX 3060 12 GB. All estimates, nothing measured. The Qwen4 figures assume enough RAM; with 16 GB expect less.

| Model | Chat tok/s | Code tok/s |
|---|---:|---:|
| **Qwen4-35B-A3B**, UD-IQ3_XXS, Strata, 256K window | **54-77** | **67-96** |
| **Muse Glimmer 30B**, ternary hybrid, 16K window, no drafting | **22-23** | **22-23** |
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

[All speed tables](INSTALLATION.md#speed-estimates-with-a-256k-window-toks) · [Muse details](docs/muse.md#expected-speed)

</details>

## 🏁 Start

<details open>
<summary><b>Install and first commands</b></summary>

x86-64 Linux, NVIDIA driver 580+, **16 GB RAM**, SSD. Target PC: NixOS, Ryzen 7 5800X, one GTX 1660 6 GB.

On NixOS first read [the NixOS steps](INSTALLATION.md#nixos) and run everything inside `nix-shell`.

16 GB is tight for Qwen4: it reads part of its weights from the SSD again and again, is slower (not measured) and may
not load at all. 24 GB or more avoids most of that.

**Disk:** Qwen4 (~28 GB download, ~20 GB setup) and one Muse file (~11 GB) are ~59 GB. With ~60 GB free that leaves no room for CUDA and the
builds: set up one of the two first.

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
bin/bun-engine download UD-IQ3_XXS      # ~28 GB
bin/bun-engine strata setup             # ~20 GB more
bin/bun-engine strata run               # http://127.0.0.1:8080/v1
```

Muse Glimmer (GPUs + CPU; untested with the real file):

```bash
bin/bun-engine build
bin/bun-engine download muse            # 11.7 GB
CARDS=0 bin/bun-engine muse --ctx 16384
```

One RTX 3060 alone, for the most tok/s: 3 bit plus a small draft model ([details](docs/muse.md#--fast-drafting-with-a-small-model);
untested with our build):

```bash
bin/bun-engine build
bin/bun-engine download muse-fast       # 13.5 GB
CARDS=0 bin/bun-engine muse --fast --ctx 16384
```

**Measure your PC** (nothing is measured yet): after the download, this starts one setting after another and writes one report to send back
([what it runs](INSTALLATION.md#muse-ternary-on-one-rtx-3060-12-gb-the-main-path-for-muse)). Stop a running server first.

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

## 🧩 Pick your setup

<details>
<summary><b>Which guide for which hardware</b></summary>

- **Fastest chat:** `strata run`, then `strata tune`
- **One RTX 3060 alone (12 GB):** Muse 3 bit fits the card whole: `download muse-iq3`, then `muse` ([guide](docs/muse.md#one-rtx-3060-alone)). Qwen4: `strata build`, `strata tune --own` ([fork kernels](INSTALLATION.md#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060)). One model at a time; nothing measured here
- **Both models on one card, one at a time:** [the pool](#-several-models-the-pool), `bun-engine pool switch NAME`
- **Coding in one project:** `strata run --lookup /your/project`, after `strata lookup build` ([what it gains](docs/lookup.md))
- **Share with friends:** `serve --users 4` (with `--muse` for Muse)
- **Search in your own files:** `download embed`, then `embed`: [embeddings](INSTALLATION.md#embeddings-for-search-in-your-own-files) on the CPU,
  port 8081 (untested with the real model)
- **Text to speech:** `speak setup`, `download neutts`, then `speak`: [speech](INSTALLATION.md#speech-text-to-speech) on the CPU, port 8082
  (untested with the real model)
- **Muse Glimmer 30B:** `download muse`, then `muse` (one RTX 3060: [the 3-bit file](docs/muse.md#one-rtx-3060-alone))
- **Coding adapter (LoRA):** `lora` ([how](docs/lora.md)) with a ready-made [DeepSeek-distilled adapter](INSTALLATION.md#7a-nvidia-gpus-with-strata-recommended-for-gpus)
  or your own; untested, never run on a GPU

With more hardware than the target PC:

- **A second GPU:** Qwen4 and Muse at once, `pool up configs/pools-rtx3060.json` ([how](docs/muse.md#with-an-rtx-3060-12-gb))
- **An FPGA board:** a second model on it, `board pack`, then `dual --strata` (needs more RAM)

All run as `bin/bun-engine <command>`. [Full options](INSTALLATION.md#which-setup-fits)

</details>

## 🧱 Several models: the pool

<details>
<summary><b>Pool commands</b></summary>

One address for several models, each on its own GPUs, boards and CPU cores. Models are added, loaded, unloaded and swapped while the pool runs.
Each model has an engine: **`strata`** (Qwen4), `muse`, `cluster`, `ternary` or `board`; engines can be mixed in one pool.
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

**Strata in the pool.** A name starting with `qwen` gets Strata by itself; any other name needs `--engine strata`. Set up the model first
(`bun-engine strata setup`). Options after `--` go to `strata run`:

```bash
bun-engine pool add qwen --gpus 0                     # Qwen4 on the ready-made Strata
bun-engine pool add qwen --gpus 0 -- --own            # instead: our own build with its patches (first: strata build)
bun-engine pool add coder --engine strata --gpus 0    # another name, same engine
bun-engine pool add muse --gpus 0 -- --strata         # Muse on Strata too (first: strata setup --muse)
```

These are alternatives for one card, not four models at once. On a GTX 1660, `--own` is what turns on patch 08 ([plan](#1-more-toks-on-the-gtx-1660)).
The commands were checked as a plan without a card (`pool plan`), **not run with a real Strata**.

**Several Qwen4 on one card:** a copy has its own name but shares the loaded model, as one more parallel user. No second copy of the model;
the names share the speed.

```bash
bun-engine pool add qwen-agent --like qwen   # a second Qwen4 name
bun-engine pool use qwen qwen-agent          # run exactly these, unload the rest
```

With more cards each can also get its own Qwen4 (`--quant`, `--label`): [how](INSTALLATION.md#several-qwen4-models).

The list is `runs/pools.json`; `bin/bun-engine pool up` runs the same file in the foreground. With two cards both can be loaded:

```json
{"gpu_pools": {"big": {"gpus": [0]}, "small": {"gpus": [1]}},
 "pools": {
  "qwen": {"engine": "strata", "gpus": "big"},
  "muse": {"engine": "muse", "gpus": "small"}}}
```

[All settings and commands](INSTALLATION.md#hardware-pools-several-models)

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

**Qwen4 on the GTX 1660** (untested on a card):

```bash
bun-engine hardware               # what on this PC slows it down
bun-engine download UD-IQ3_XXS    # ~28 GB
bun-engine strata setup           # ~20 GB more
bun-engine strata tune            # tries settings, keeps the fastest
bun-engine start qwen             # http://127.0.0.1:8080/v1
bun-engine bench                  # tok/s of the running server
```

| Server (`start NAME`) | Port | What it is | Needs first |
|---|---:|---|---|
| `qwen` | 8080 | Qwen4 on Strata | `download UD-IQ3_XXS`, `strata setup` |
| `muse` | 8080 | Muse Glimmer | `build`, `download muse` |
| `bantam` | 8080 | llama.cpp (Bantam) with FPGA boards: `--quant UD-IQ3_XXS` | `build` (CUDA), `download` |
| `cluster` | 8080 | one model on several GPUs and boards | `build`, `download` |
| `ternary MODEL` | 8080 | a ternary GGUF | `ternary build`, `ternary download ORG/REPO` |
| `host` | 8080 | bun-engine's own CPU + FPGA engine | `build-host`, its model |
| `embed` | 8081 | embeddings | `build`, `download embed` |
| `speak` | 8082 | text to speech | `speak setup`, `download neutts` |
| `pool` | 8000 | several models behind one address | `pool add NAME` |

Servers on port 8080 run one at a time, or give the next one `--port N`.

| To do this | Commands |
|---|---|
| See a plan without starting | `start NAME --dry-run` for `muse`, `qwen`, `bantam`, `cluster`, `host` |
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

[More about it](INSTALLATION.md#bun-engine-start-stop-status-and-a-web-page)

</details>

## 🍴 Forks that may be faster (Strata and llama.cpp)

<details>
<summary><b>Forks and their claims</b></summary>

As of 27 December 2026. Numbers are the authors' own: **nothing below was measured here**. Both engines here are built from the newest upstream code of that week (Strata of 25 December, llama.cpp of 27 December). **No fork found has a published speed for a 3-bit Qwen4 on a GTX 1660.**

### 🧭 Questionnaire: which fork is for you?

Tap your answer to open the next question.

**Which engine?**

<details>
<summary>⚡ Strata (runs Qwen4 here)</summary>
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
- Short of RAM, or old chats slow to reopen? `strata run --set STRATA_RAM_KEEP_GIB=4 -- --conversation-cache-min-free-mib 768` (from [a GTX 1660 SUPER setup](https://github.com/nicoloproietti/qwen4-gtx1660) on an older Strata)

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

- **Qwen4:** no fork needed. `strata build`, then `strata tune --own` tries the three kernels taken from forks (patches 01-03); check the answers with `strata check`. Patch 01 does nothing for 3-bit files. Never run on a card ([steps](INSTALLATION.md#strata-forks-faster-kernels-and-a-second-muse-engine-rtx-3060))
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
<summary>🦙 llama.cpp (runs Muse, ternary and others here)</summary>
<blockquote>

**What do you have, or want?**

<details>
<summary>A mixture-of-experts model that does not fit on a 6 GB card</summary>
<blockquote>

- Already built in: the expert cache (`--moe-cache-mib`, `--moe-cache-fit`). [One Reddit post](https://www.reddit.com/r/LocalLLM/comments/1yl8ybx/qwen330ba3b_on_a_6gb_gtx_1660_super_11_to_34_toks/): Qwen3-30B-A3B IQ3_XXS on a GTX 1660 SUPER, 11 → 34 tok/s
- [tandem.cpp](https://github.com/ewhacc/tandem.cpp) builds on that cache. Its changes are in our llama.cpp (patches 11-14, `tandem-server`); never run on a GPU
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

- Not measured on a GTX 1660. For Qwen4, start with Strata
- [tandem.cpp's author](https://github.com/ewhacc/tandem.cpp): with 16 GB RAM his llama.cpp won, 85 against 20 tok/s (RTX 5070 Ti, 4-bit file); with 64 GB RAM Strata led at small caches

</blockquote>
</details>

No answer here has a speed measured on your cards yet.

### Worth a test on the GTX 1660

| Fork | What the authors say | Catch | State here |
|---|---|---|---|
| [tandem.cpp](https://github.com/ewhacc/tandem.cpp) (llama.cpp) | keeps the most used experts on the card. Qwen4-35B, 16 GB RAM: 85 tok/s against 20 with Strata 0.2.30 | an RTX 5070 Ti held to 7.8 GB free, 4-bit file (UD-Q4_K_XL). With 64 GB RAM Strata was ahead on small caches. No GTX 16 tested | llama.cpp patches 11-14, never run on a GPU |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) itself (`--moe-cache-mib`, `--moe-cache-fit`) | the expert cache that tandem.cpp builds on. One Reddit post: 11 → 34 tok/s on a GTX 1660 SUPER | Qwen3-30B, not Qwen4; not checked | already in our build |
| [qwen4-gtx1660](https://github.com/nicoloproietti/qwen4-gtx1660) (settings and measurements, not a fork) | GTX 1660 SUPER, 16 GB RAM. Prompt: 89 tok/s with Strata 0.1.83, about 550 with RustingStrata 1.8.6. Answers: 50-73 tok/s with either | 2-bit file (IQ2_S). That Strata is older than the GTX 16 prompt work used here, so the prompt gap today is unknown | RAM settings in the questionnaire |
| [JustMeROMs/Strata](https://github.com/JustMeROMs/Strata) | two GTX 1660 SUPER: 35-37 tok/s answers, about 86 tok/s prompt | needs two cards | not taken: Strata here splits over cards itself |
| [RustingStrata](https://github.com/RustingStudio/RustingStrata) (own engine, Rust) | testers: 54 tok/s on a GTX 1660 SUPER (IQ2_XXS file, 32 GB RAM) | a second engine with its own licence | removed from this repo; its ideas are our Strata patches 07 and 08 (never run on a card) |

Already in the Strata version used here: faster prompt layers for GTX 16 cards (Strata PR 9974; its author reports 2.2x prompt speed on a GTX 1660 SUPER), on without a switch.

### Worth a test on one RTX 3060

| Fork | What it gives | Catch | State here |
|---|---|---|---|
| [persano/dangerous-strata](https://github.com/persano/dangerous-strata) | Qwen4 kernels for RTX 30 | the int8 one does nothing for 3-bit files | Strata patches 01-03, never run on a card |
| [alesha-pro/strata](https://github.com/alesha-pro/strata), branch `muse-glimmer15-sm86` | a second Muse engine | needs CUDA 13 | Strata patch 05, `muse --glimmer15`, never run here |
| [0xVirlx](https://github.com/0xVirlx/muse-glimmer-1.5-rtx3060-12gb) (llama.cpp setup) | 21 tok/s with a 3-bit Muse, their own measurement | older llama.cpp | its kernel is llama.cpp patch 03 |
| [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) (llama.cpp) | made for 12 GB and RTX 30 | not checked | not taken |

### Forks for other PCs, or with other answers

| Fork | Why not on this PC | State here |
|---|---|---|
| [persano/dangerous-strata](https://github.com/persano/dangerous-strata) | kernels for RTX 30 | three taken: Strata patches 01-03 |
| [alesha-pro/strata](https://github.com/alesha-pro/strata), branch `muse-glimmer15-sm86` | Muse on RTX 30 | taken: Strata patch 05 |
| [strata-scoria](https://github.com/dzubakin/strata-scoria) | the large gains skip experts, so the answers change | its exact parts are in Strata |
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

Papers the engine could pick up. **Built, all opt-in: AgSpec-style lookup ([docs/lookup.md](docs/lookup.md), Strata and Muse), DraftBridge (Strata, `STRATA_DRAFTBRIDGE=1`) and LibraSpec (Muse only, [docs/muse.md](docs/muse.md#--draft-alpha-draft-length-by-confidence)). Nothing else here is built into the engine, and nothing is measured on the cards.** For LuckySpec there are [measuring tools](research_notes/luckyspec/README.md). Numbers under "reported" are the authors' own, mostly on large GPUs.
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

- `strata run -- --prefill 8192` (or 4096, default `auto`): bigger pieces mean fewer passes over the experts ([Tideway](https://arxiv.org/abs/2611.14848)). Needs more video memory, which a 6 GB card may not have; answers can differ very slightly. Not tried here
- `strata run --set STRATA_PROMPT_ATTN_OLD=1`: prompt attention without tensor-core instructions; `strata tune` tries it by itself

</blockquote>
</details>

<details>
<summary>Build Strata myself</summary>
<blockquote>

- **Patch 08** (`strata build`, `strata run --own`): no tensor-core instructions in any prompt kernel, after RustingStrata. Never run on a card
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
- **Not built yet:** [HybridSpec](https://arxiv.org/abs/2611.04055), [SpecFit](https://arxiv.org/abs/2610.15417)

</blockquote>
</details>

<details>
<summary>Yes, with a switch</summary>
<blockquote>

- [LuckySpec](https://arxiv.org/abs/2612.19204) for Qwen4 on Strata, not built yet ([measuring tools](research_notes/luckyspec/README.md))
- GTX 16 only: fp16 prompt attention, `STRATA_PA_F16=1` (Strata patch 07, never run on a card)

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
- **Not built yet:** [DraftBridge](https://arxiv.org/abs/2612.23924)

</blockquote>
</details>

<details>
<summary>Qwen4 on Strata</summary>
<blockquote>

- **Opt-in patch:** [lookup drafting](docs/lookup.md), `strata run --lookup DIR`
- **Opt-in patch, never run on a GPU:** [DraftBridge](https://arxiv.org/abs/2612.23924), `STRATA_DRAFTBRIDGE=1` (`strata tune --own` tries it)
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

- [HiState](https://arxiv.org/abs/2610.41508), and category 4 below. Not built yet

</blockquote>
</details>

<details>
<summary>Several requests at once are slow</summary>
<blockquote>

- [BigRabbit](https://arxiv.org/abs/2612.22935), not built yet; exactness not checked

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>🔌 More from the FPGA boards</summary>
<blockquote>

- Categories 5 (expert placement) and 8 (boards and links) below. These are ideas; none is built

</blockquote>
</details>

No answer here has a speed measured on your cards yet.

### What do you want?

| If you want | Look at | It would let you | In Strata today |
|---|---|---|---|
| Faster prompt reading on a GTX 1660 | 11 | wait less before the first token | `--prefill`, patches 07 and 08 |
| Faster answers | 1, 2 | waste less time checking wrong guesses | MTP drafts, `STRATA_SPEC_COST` |
| Faster coding and agent work | 3, 9 | reuse text that is already in the chat or repository | `--lookup` (patch 04), DraftBridge (patch 06) |
| Instant resume of long chats, more users | 4, 6 | keep many more sessions ready in the same RAM | snapshots of long chats (`.tfss`) |
| Less waiting for experts | 5 | hide loading and share the work between users | expert cache in VRAM |
| Smaller files, less DDR4 traffic | 7 | fit more experts on a board or read them faster | 3-bit files are the smallest used here |
| A faster new FPGA core | 8 | use the links and DSP blocks better | not a Strata topic |

### Try first (for the 3-bit models)

1. **What is built already**, on the GTX 1660: `strata tune --own` tries DraftBridge and the draft length by cost, and only offers fp16
   prompt attention (its sums differ). One run, no new code; it needs the engine of `strata build`.
2. **LuckySpec on Qwen4 + Strata**, opt-in ([in the plan](#4-luckyspec-expert-pruning-in-strata)). *What if:* if the paper's gain carried over, the estimated 34-48 tok/s on the GTX 1660 would become about 36-54, at some risk to answer quality.
3. **HybridSpec or LibraSpec for Strata**, only if `STRATA_SPEC_COST` leaves something on the table.
4. **AgSpec-style lookup drafting:** built as an opt-in patch to Strata ([how](docs/lookup.md)). In a replay without a GPU it saved only 1-6 % of the steps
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

#### [SpecFit](https://arxiv.org/abs/2610.15417) ★

- **What it does:** Guesses form a tree of alternatives. It picks the branches with the most expected correct tokens per millisecond, so two guesses that share experts are cheaper than two that do not.
- **What you get:** Reported up to 21.6 % faster than the same drafter without it. Lets you check several alternatives without paying for every expert.
- *Output exact · effort M*

#### [EcoSpec](https://arxiv.org/abs/2607.12696)

- **What it does:** Prefers guesses that reuse experts already selected.
- **What you get:** Reported up to 1.62x on much larger models. Fewer expert reads per accepted token.
- *Output exact · effort M*

#### [LuckySpec](https://arxiv.org/abs/2612.19204)

- **What it does:** While checking several guesses, skips experts that hardly matter for the result. No training needed.
- **What you get:** Reported +5.9-12.3 % decode on Qwen4-35B-A3B in Strata on a 24 GB L4, your model family and engine. Your cards are smaller, so measure it.
- ***Lossy** · effort S-M*

#### [LibraSpec](https://arxiv.org/abs/2608.08721)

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

#### [AgSpec](https://arxiv.org/abs/2610.01108) ★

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

#### [Bevy](https://arxiv.org/abs/2611.04794)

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

#### [CCAMoE](https://arxiv.org/abs/2611.28550)

- **What it does:** Drafts with only the experts already in the cache, so no separate draft model is needed.
- **What you get:** Reported up to 2.33x lower latency. Frees draft-model VRAM for more hot experts.
- *Check exactness in the paper · effort L*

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

#### [BigRabbit](https://arxiv.org/abs/2612.22935) ★ · no popularity signal found

- **What it does:** Keeps changing how many requests run together, because request state and expert cache share the GPU memory.
- **What you get:** Reported up to 1.75x the decode throughput of "Strata" on consumer GPUs. That this is the Strata used here is likely, not confirmed.
- *Exactness not checked · effort M*

#### [HiState](https://arxiv.org/abs/2610.41508) ★ · no upvote count

- **What it does:** Keeps old recurrent checkpoints on SSD and KV entries in fast memory.
- **What you get:** Faster first token when an agent goes back to an earlier context. Reported up to 5.73x on p99 against vLLM-Marconi.
- *Output exact (my assessment) · effort S-M*

#### [DraftBridge](https://arxiv.org/abs/2612.23924) · no popularity signal found

- **What it does:** Uses the first drafted tokens to find matching places in the context and verifies them together with the draft as one tree.
- **What you get:** Reported 1.05-3.83x over the same drafter on code editing, on 8B models. No training, but it needs tree verification.
- **Here:** built for Strata, off by default: `STRATA_DRAFTBRIDGE=1` (patch 06). Never run on a GPU.
- *Output exact · effort M*

</details>

<details>
<summary><b>11. Reading prompts faster on a GTX 1660, Strata (added 2026-12-27)</b></summary>

Measured by a user with our setup: [about 137 tok/s](https://github.com/BenediktChlopik/bun-engine/issues/23) reading against 32-34 writing. Which part of
reading is slow on this card (kernels, loading experts, or the CPU) is **not measured**; do that first with `STRATA_PREFILL_TIMING`, so the right idea gets built.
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

#### [DuoServe-MoE](https://arxiv.org/abs/2509.07379) and [Ostinato](https://arxiv.org/abs/2611.11533)

- **What they do:** DuoServe-MoE fetches experts differently for reading and answering. Ostinato targets the short prompts between an agent's tool calls.
- **What you get:** Only the abstracts were read; no figure taken.
- *Effort M-L*

</details>

</details>

## 📚 More

- [Install step by step](INSTALLATION.md)
- [`bun-engine`: start, stop, status](INSTALLATION.md#bun-engine-start-stop-status-and-a-web-page) · [dashboard and command line guide](#-dashboard-and-command-line)
- [What the FPGAs are good for](INSTALLATION.md#what-the-fpgas-are-good-for)
- [A coding LoRA: train, load, compare](docs/lora.md)
- [Several users](INSTALLATION.md#several-users)
- [Measuring protocol](docs/benchmarking.md) · [Muse on Strata](docs/muse.md#muse-on-strata) · [boards: emergency stop](docs/bantam.md#emergency-stop)
- [Roadmap](#-plan) · [new FPGA core](#new-fpga-core-the-whole-model-on-the-boards)
- Notes: [LuckySpec](research_notes/luckyspec/README.md) · [embeddings with Brainsmith](research_notes/brainsmith/README.md) · [coding LoRA](research_notes/fable5_lora/README.md)
- [How it works](INSTALLATION.md#how-it-works) · [tests](#tests) · [problems](INSTALLATION.md#problems)

Built on [TritFabric](https://github.com/flufy3d/TritFabric), [Bantam](https://github.com/mohamed-rabee3/bantam) and
[Strata](https://github.com/Niko1221/Strata). [MIT](LICENSE). Code taken from others keeps its license next to the patches.

> Uses RustingStrata by Vasyl Trefilov.

Earlier commits contain its source under its own license; the idea behind Strata patch 07 comes from there.
