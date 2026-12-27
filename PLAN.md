# Plan

Open work only. What is finished is described in the [README](README.md), [INSTALLATION.md](INSTALLATION.md) and [docs](docs/). All tok/s are
estimates unless marked as measured.

**Target PC: NixOS, Ryzen 7 5800X, 16 GB RAM, one RTX 3060 12 GB** ([issue #5](https://github.com/BenediktChlopik/bun-engine/issues/5)). `dual` needs more RAM. Estimates for other cards or CPUs do not carry over.
**Use:** coding and agents, general chat, long contexts up to 256K.
**Run on this PC so far** (26 December 2026): `build-fast`. No model has answered there and nothing is measured.

**Order:**

1. [Muse ternary hybrid on the RTX 3060](#1-muse-ternary-hybrid-on-the-rtx-3060)
2. [Qwen4 with Strata, for coding](#2-qwen4-with-strata-for-coding)
3. [LuckySpec](#3-luckyspec-expert-pruning-in-strata)
4. [Coding LoRA](#4-coding-lora-issue-2)
5. [Embeddings](#5-embeddings)
6. [StepJEPA](#6-stepjepa)
7. [Muse through Strata](#7-muse-through-strata)
8. [A 100B+ model on three cards](#8-a-100b-model-on-three-cards)
9. [Speech](#9-speech)
10. [One binary, few commands](#10-one-binary-few-commands)

The [FPGA boards](#fpga-boards-optional) are optional. **Main models first** ([ADR 0008](docs/decisions/0008-three-bit-first.md)):
Qwen4 as UD-IQ3_XXS and Muse as the ternary hybrid come before AitherZeal.

Also open, without a place in this order: [built, never run for real](#built-never-run-for-real) and
[open issues](#open-issues-not-yet-in-the-order). The papers under [Research ideas](README.md#-research-ideas-december-2026) are candidates, not
planned work: AgSpec lookup and LibraSpec are built, LuckySpec is section 3.

## 1. Muse ternary hybrid on the RTX 3060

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

## 2. Qwen4 with Strata, for coding

Strata is installed ready-made ([steps](INSTALLATION.md#7a-nvidia-gpus-with-strata-recommended-for-gpus)). It has not run on this PC.

- [ ] `strata setup`, `strata run`, `strata tune`, then `bin/bun-engine measure qwen` (also behind a long prompt and 2 requests at once) and send
      back `runs/measure/qwen.md`. Two at once mainly shortens waiting: on a similar model and a 12 GB card others got little more total speed than
      one at a time with drafts (0.99-1.15x, [source](https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md)).
- [ ] `strata lookup build`, then `strata lookup replay` on your own sessions and `measure qwen --lookup /your/project`.
- [ ] DFlash2 acceptance and tok/s.
- [ ] Swapping on the real card: both models in the pool ([commands](INSTALLATION.md#add-load-unload-and-swap-models-while-the-pool-runs)),
      `bin/bun-engine model switch` in both directions and the same from `bin/bun-engine web`. Is the video memory free in time, and does Strata end with
      everything it started? Only tried with stand-ins and a tiny model.

## 3. LuckySpec: expert pruning in Strata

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

## 4. Coding LoRA (issue #2)

The [tools](docs/lora.md) are built and tested with a tiny model. No training on the FABLE-5 traces, which are Claude outputs.

- [ ] Run the [steps](docs/lora.md#the-ready-made-coding-adapter-issue-2) for the
      [DeepSeek-distilled adapter](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-DeepSeek-V4.1-Flash-Coding-Distilled-GGUF) on the GPU:
      does `lora check` accept it with the real files, does it answer better, and how much of it survives the rounding into UD-IQ3_XXS?

## 5. Embeddings

Low priority; [issue #1](https://github.com/BenediktChlopik/bun-engine/issues/1) is closed as not planned. The FPGA route needs an AMD card
([Brainsmith](research_notes/brainsmith/README.md)), so this is GPU or CPU work.

- [ ] `bin/bun-engine download embed`, then `bin/bun-engine embed` ([steps](INSTALLATION.md#embeddings-for-search-in-your-own-files)) serves
      Qwen3-Embedding-0.6B. Tried with a small stand-in model only: run it with the real one.

## 6. StepJEPA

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

## 7. Muse through Strata

**Goal: in the future Muse runs through Strata**, as Qwen4 does; today it runs through llama.cpp. llama.cpp stays the Muse path until Strata is at
least as good. `strata setup --muse` and `muse --strata` are there ([docs](docs/muse.md#muse-on-strata)); nothing of it has run on a card.

- The engine is ready-made (`strata-glimmer` 0.1.94, CUDA 12 and 13). By Strata's estimate a 12 GB card with 16 GB of RAM runs it, with part of the
  file in RAM.
- It reads the IQ3_XXS file of `download muse-fast` and Meta's Q4_K, **not the ternary files**. So the ternary hybrid stays on llama.cpp.
- Drafting from files (`--lookup`) is llama.cpp's only.

- [ ] **Compare on the card:** `strata setup --muse`, then `measure muse`: "3-bit in Strata" beside llama.cpp's 3-bit rows, tok/s and the three
      answers. Then decide the path for the 3-bit file.

## 8. A 100B+ model on three cards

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

## 9. Speech

The [server](INSTALLATION.md#speech-text-to-speech) for NeuTTS Mini 1 is built and tested with stand-ins ([issue #19](https://github.com/BenediktChlopik/bun-engine/issues/19)).
It has not run with the model.

- [ ] Accept the model's terms, read its licence, `speak setup`, `download neutts`, `bun-engine start speak` on the PC (NixOS): does German sound right?
- [ ] `speak measure`: time to the first audio, speed, memory. Then `bench` alone and during `speak measure --repeat 20`: what does it cost the chat model?

## 10. One binary, few commands

Asked for on 27 December 2026: all programs merged into one binary, and much fewer commands. Step 2 is built; the one binary is not. It is written for the GTX 1660
PC of [AGENTS.md](AGENTS.md). Today there are 39 command words (52 commands with their subcommands), about 11,000 lines of Python, three build shells and
seven engines.

### Commands: 6 instead of 39

```bash
bun-engine status               # also plain "bun-engine": what runs, what is installed, what limits this PC
bun-engine get [MODEL]          # download and prepare (asks first, checks the checksum); without MODEL: the list
bun-engine start [MODEL...]     # API and web page on http://127.0.0.1:8080; without MODEL: only the web page
bun-engine stop [MODEL...]      # without MODEL: everything
bun-engine logs [MODEL] [-f]
bun-engine bench [MODEL]        # tok/s; --report: all measuring steps; --tune: keep the fastest settings
```

`MODEL` is `qwen`, `muse`, `embed`, `speak`, `aitherzeal` or the path of a GGUF file. The engine follows from the model and the cards, and `status` says
which one was picked. Options of `start`: `--ctx`, `--port`, `--fast`, `--gpu`, `--foreground`, `--dry-run`, and the engine's own after `--`. Rarer:
`--users`, `--keys`, `--lora`, `--lookup`, `--lend`.

| Today | Then |
|---|---|
| `strata`, `rusting`, `muse`, `run`, `cluster`, `ternary`, `embed`, `speak`, `host`, `serve`, `dual` | `start MODEL` |
| `web` | part of `start` |
| `pool`, `model` and their subcommands | `start A B`, `stop A`; a pool file: `start --config FILE` |
| `users`, `worker` | `start --keys FILE`, `start --lend ADDRESS` |
| `download`, `split-model`, `pack`, the `setup` steps | `get` |
| `build`, `build-fast`, `build-glimmer15`, `build-host`, the `build` steps | gone: the binary is built once |
| `update` | git, see [below](#engines-stay-updatable-with-git) |
| `bench`, `measure`, `tune`, `cpu-speed`, `strata tune`, `rusting tune`, `strata check` | `bench` |
| `hardware`, `check`, `layers` | `status` |
| `lora on`, `lora off` | `start --lora FILE` |
| `lora` data and training, `trunk4`, `board` | development scripts, no command |

### The binary

One executable from one `nix build`. It unpacks and starts no second program: what is a program today becomes a function inside it (a server in the
background is the same binary started again).

| Program today | In the binary |
|---|---|
| `rustingstrata` | the body: Rust, with a server, a web page and downloads. Much of its server setup is in `main.rs` (10,000 lines), so call that at first (one small patch) |
| `llama-server`, `llama-fit-params`, `llama-quantize`, `ggml-rpc-server`, from three llama.cpp trees | all three trees linked in, each with its names hidden (below) |
| the FPGA plugin `libggml-bun-engine.so` | compiled into the llama.cpp trees that use it |
| from `host/`: `bun-engine` (same name as our command), `bun-engine-server`, `fpga_pack_weights`, `tf_cpu_speed` | linked in, behind `start`, `get` and `bench` |
| the Strata engine and its Python server | decision A |
| `glimmer_runner` and its Python server | left out: it needs CUDA 13, which cannot build the GTX 1660's settings |
| NeuTTS Mini 1, a Python package | through its C interface (not checked) |
| tests, benchmarks, test oracles | stay separate, they are not the product |

Outside the binary stay NVIDIA's driver and run-time compiler (NVRTC), and the models.

**Same names several times.** Three llama.cpp trees and Strata each bring their own ggml, and these copies collide in one program. For each
copy: compile with `-fno-gnu-unique`, join it with `ld -r --force-group-allocation`, then hide all but its entry with `objcopy --keep-global-symbol`.
Tried with a toy pair of engines with identical names: each used its own code, and without those two flags the link failed. **Not tried with CUDA code,
llama.cpp or Rust.**

### Engines stay updatable with git

Asked for on 27 December 2026. So the three llama.cpp trees are **not** merged by hand into one: every update of one of them would then be a port. The
price is a larger binary.

| Engine | Its git source | Today |
|---|---|---|
| llama.cpp (Muse, embeddings) | `ggml-org/llama.cpp` | fetched by the build, `patches/fast-engine` |
| llama.cpp, ternary | `PrismML-Eng/llama.cpp`, branch `prism` | fetched by the build, `patches/prism` |
| Bantam | our fork `BenediktChlopik/bantam` | a submodule already |
| Strata | `Niko1221/Strata` | fetched by the setup, `patches/strata-forks` |
| RustingStrata | `RustingStudio/RustingStrata` | **a copied folder with our changes inside: git cannot update it** |

Rules:

1. Each engine is a git submodule in `third_party/`, pinned to one commit and never edited there.
2. Our changes are patch files in `patches/<engine>/`, one change per file; the build applies them to a copy. For RustingStrata they come out of our two
   commits since the copy (`4866f0b`, `a8b4808`).
3. The gluing stays outside their code: their own CMake or cargo builds the static libraries (we copy none of their file lists), `-Dmain=...` with a small
   file of ours makes the entry, `ld -r` and `objcopy` hide the names.
4. We use their program entry and command line options, not their internal functions.

Moving an engine to a newer version is a script in the repository, not a `bun-engine` command:

```bash
scripts/update-engine.sh llama.cpp   # fetch, apply our patches with git am --3way, build, run the tests
git commit                           # the new pin, and the patches if they changed
```

The pin moves only if patches, build and tests pass. Otherwise nothing changes and the script names the patch that no longer fits; it is fixed like any
git conflict (`git am --continue`).

On the PC: `git pull && git submodule update --init && nix build`. The flake has to set `inputs.self.submodules = true` (Nix 2.27 or newer), or Nix builds
without the engines. Each engine is its own Nix build step, so an update compiles that engine only and links again.

Limit: git makes an update easy, not certain. Upstream can rename options or answer differently, and the tests run with tiny models without CUDA.

### To decide

- **A. Qwen4 engine.** Recommended: RustingStrata only, if it keeps up with Strata on the GTX 1660. Strata's server is Python (38,700 lines without tests):
  keeping it means rewriting that, or putting a Python interpreter into the binary.
- **B. Muse engine.** Recommended: llama.cpp. RustingStrata would give one engine for both models, but it answers Muse greedily only, its author tested an
  INT4-Q4_K file, and our ternary and IQ3_XXS files are untried there.
- **C. FPGA and AitherZeal code.** In, because all programs are to be merged. The target PC has no board and AitherZeal needs 32 GB: leaving it out would
  make the work much smaller.

### Steps

- [ ] **0. Measure and decide** (small, needs the PC): `measure qwen` and `measure rusting` on the GTX 1660; try the Muse files in RustingStrata.
- [ ] **1. Engines as git submodules** (medium): RustingStrata's copy becomes a submodule with patches, the fetched engines become submodules, plus
      `scripts/update-engine.sh`. Useful on its own, before anything is merged.
- [ ] **2. Link test** (small): RustingStrata and two llama.cpp trees with CUDA in one binary. If it fails, the fallback is one file that carries the
      other programs and unpacks them: one file, but not one program.
- [x] **2. The 6 commands on today's Python.** The old words keep working and print the new form. Tested with stand-ins only, never on a card.
      Not as above yet: the web page is still on port 8090 (`start` without MODEL), two chat models at once answer on the pool's port,
      `start` has no `--users`, `--keys`, `--lora` or `--config` (use `serve`, `lora on`, `runs/pools.json`), `--fast` is Muse's and
      RustingStrata's only, and `get` has no `aitherzeal`.
- [ ] **3. One llama.cpp** (large): Bantam's, `fast-engine` and PrismML's patches on one commit; the tests give the same answers as before.
- [ ] **4. The Rust binary** (large): the 6 commands, the web page inside; what is not ported yet still calls the scripts.
- [ ] **5. Link the rest in** (large), delete the Python command line, the ported scripts and the old build steps, update the docs.

**Done when** `nix build` on the target PC gives one file, `bun-engine get qwen && bun-engine start qwen` answers with no Python and no second program,
and a newer engine needs only the script and one commit, as long as our patches still fit.

RustingStrata has [its own licence](third_party/rustingstrata/LICENSE.md): the binary must keep it, credit Vasyl Trefilov and list our changes, and may
not be sold as an engine.

## Built, never run for real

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

## Open issues, not yet in the order

Speed figures in these issues are estimates or were reported by others; none was measured here. Ask before downloading models.
[#5](https://github.com/BenediktChlopik/bun-engine/issues/5), about IQ3_XXS on this PC, is open too; no model has answered there yet.

**Faster engines** ([#11](https://github.com/BenediktChlopik/bun-engine/issues/11), [#12](https://github.com/BenediktChlopik/bun-engine/issues/12)). Read source and install scripts first; switch only if it is faster and answers as well.

- [ ] Qwen4: build [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) from a pinned tag on NixOS and compare it with upstream Strata, same
      prompts and card.
- [ ] Muse: compare Betelgeuse and the [alesha-pro Strata branch](https://github.com/alesha-pro/Strata/tree/muse-glimmer15-sm86) against
      `measure muse` with our ternary file. Betelgeuse needs its own conversion of Meta's weights.

**RTX 2060 or GTX 1660 alone at 256K** ([#14](https://github.com/BenediktChlopik/bun-engine/issues/14) to [#17](https://github.com/BenediktChlopik/bun-engine/issues/17)). Not the target PC.

- [ ] Qwen4 ([#14](https://github.com/BenediktChlopik/bun-engine/issues/14), [#16](https://github.com/BenediktChlopik/bun-engine/issues/16)): `strata setup --ctx 262144`, `strata tune`, `measure qwen` with RAM and swap. Code and guide are there; nothing
      has run on these cards.
- [ ] Muse ([#15](https://github.com/BenediktChlopik/bun-engine/issues/15), [#17](https://github.com/BenediktChlopik/bun-engine/issues/17)): `muse --ctx 262144 --dry-run`; does it load within 16 GB of RAM? Measure with and without `--kv-host`.

- [ ] **Which engine on these cards:** same prompts and card, [RustingStrata](INSTALLATION.md#rustingstrata-a-second-engine-for-the-gtx-1660-and-rtx-2060)
      (`rusting build`, `rusting run`) against `strata`, on the GTX 1660 and the RTX 2060: tok/s, RAM with 16 GB, and whether the answers are the same.
      Built into the repository on 26 December 2026, never run on a card.
- [ ] **Which drafting pays off there:** `bin/bun-engine measure rusting` on the GTX 1660: plain, `--fast`, `--fast --bridge`, `--mtp 4`
      with and without `--specfit` ([#22](https://github.com/BenediktChlopik/bun-engine/issues/22)); tok/s, same answers, what was read from disk.

**Music**

- [ ] **ACE Music v1 Flash**, songs from text ([#18](https://github.com/BenediktChlopik/bun-engine/issues/18)): read licence and install script, try `acemusic` with vLLM on NixOS, measure on the 3060, add it
      to `bin/bun-engine`. Nothing tried.

## FPGA boards (optional)

- [ ] **Muse ternary on the boards:** today they take only Q4_K layers. Open: repack TQ1_0 to PTQ1_0 at upload (not verified).
- [ ] `bin/bun-engine cpu-speed`: how much the CPU can take over from the boards.
- [ ] One real board (`board pack`, `board tune`, `bench`), then several.
- [ ] How much the two `dual` servers slow each other (`bench --with`).

### More tok/s

| Upgrade | tok/s now -> possible | State |
|---|---|---|
| [New core](#new-fpga-core-the-whole-model-on-the-boards) | see below | in work |
| llama.cpp: all ten kernel fusions ([why](docs/gpu-launches.md)) | 36-42 -> at best 39-53; slower than Strata | idea |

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

- [ ] **Four user slots in the new core**, designed in from the start. More users add little; 4 boards alone hold about 6 at 16K.
  [Design](fpga/rtl/nc/README.md#several-users); the linear attention takes several users (simulated), the rest comes with the sequencer.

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

## Speed details

**llama.cpp** (needed for boards in the same chat). New chat / window nearly full.

| GPU | No FPGA | With FPGA |
|---|---:|---:|
| **2060 + 1660, newer engine, `--mtp`** | **37-47** / 30-38 | 45-57 / 35-45 † |
| ↳ writing code | **41-47** / 34-38 | 50-57 / 39-45 † |
| 2060 + 1660, newer engine | 35-39 / 28-31 | - |
| 2060 + 1660, Bantam's engine, `--mtp` | 35-41 / 29-34 | 39-46 / 31-38 |
| ↳ writing code | 39-41 / 32-34 | 43-46 / 35-38 |
| RTX 2060 or 1660 SUPER | 24-25 / 20-21 | 1: 24-27 / 20-23, 3: 26-29 / 22-24 |
| RTX 3060 12 GB alone | not estimated (Strata: 54-77, [README](README.md#-speed)) | not estimated |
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

## Tests

With random-weight models of the real shape, simulated boards and CPU processes as GPUs, the output matches plain llama.cpp or the original engine
(all tokens, or up to a near tie). `build-fast` compiles on the target PC; Strata compiles for these cards but has not run.
**Not tested:** running on CUDA, real boards, accepted `--mtp` guesses, a real network.

```bash
for t in tune users bench measure embed spec_matrix cache_sim dual strata lookup board luckyspec muse_plan pools cli lora stepjepa speak glimmer15 hardware expert_groups rusting; do python3 tests/bantam/${t}_check.py; done   # no model, GPU or board
python3 tests/bantam/muse_draft_check.py --bin /path/llama.cpp/build/bin --work /tmp/muse-draft   # muse --draft-alpha and --lookup, tiny models (build-fast engine, numpy)
python3 tests/bantam/iq3_kernel_check.py   # the faster IQ3 kernel against llama.cpp's own (needs the llama.cpp sources of build-fast)
python3 tests/bantam/lora_check.py --llama /path/llama.cpp   # the whole LoRA chain with a tiny model: needs a built llama.cpp, torch, transformers, peft, trl
```
