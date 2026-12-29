# Muse Glimmer 1.5 30B on GPUs + FPGAs

**This page is about Muse on llama.cpp:** `bun-engine muse`, or `start muse --llama`. Without `--llama`, `start muse` runs on RustingStrata since 29 December 2026 ([how, and its limits](../README.md#rusting-muse)).

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is a **dense** model: 52 layers, 6,656 wide, feed-forward
size 19,968. It has no experts, so every token reads all weights (15.7 GB as Q4_K). Two 6 GB cards hold a bit more than half of them.

## The model files

The main model is HCHs' **ternary hybrid** ([model page](https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF);
[pure](https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF); Apache 2.0 and Meta's usage policy). We download the
**TQ1_0 repack**: a standard type that the llama.cpp of `llama build` computes in CUDA, so their llama.cpp fork is not needed.

| `download` | Feed-forward weights | Size | Perplexity (lower is better) | KLD to official |
|---|---|---:|---:|---:|
| `muse` (default) | gate and up ternary, down 4 bit | 11.7 GB | 9.25 | 0.503 |
| `muse-ternary` | all ternary | 8.8 GB | 16.93 | 1.178 |
| `muse-q4k` (for boards) | 4 bit | 15.7 GB | 6.3 | 0 |

The quality numbers are the authors' (WikiText-2, state of December 2026), not ours. Both ternary files answer worse than Q4_K, **the pure
one much worse**.

```bash
bin/bun-engine llama build
bin/bun-engine download muse
bin/bun-engine muse --ctx 16384
```

- **Boards:** not usable with the ternary files yet; `muse.py` gives them Q4_K layers only. The weights could be repacked for them without loss (`third_party/tritfabric/host/include/tritfabric/tq1_repack.hpp`), the rest is not built.
- **Speed** (`benchmarks/estimate_tps.py`), RTX 2060 + GTX 1660: hybrid 9-12 tok/s, pure about 23. Estimates; nobody has measured CUDA's ternary
  kernels on these cards.
- **Tested:** `tests/bantam/muse_check.py --ternary --cards 0`: a small random TQ1_0 model on CPU, 16 of 16 tokens equal. Not tested: the real
  files, CUDA.
- [g023's PTQ1_0 model](https://huggingface.co/g023/Ternary-Muse-Glimmer-1.5-30B-PTQ1_0) is not supported: its repository holds the GGUF only,
  and we found no published program that runs it.

## With an RTX 3060 12 GB

`muse` knows the card: it becomes the main one, and when all layers fit the GPUs, the faster cards get as many as they have room for.

| Cards | Q4_K (15.7 GB) | Hybrid (11.7 GB) | Pure ternary (8.8 GB) |
|---|---:|---:|---:|
| RTX 3060 | 4-7 | 22-23 | 34 |
| + GTX 1660 | 15 | 25 | 34 |
| + RTX 2060 | 18 | 25 | 34 |

tok/s, 16K, no draft model, no boards. **Estimates, nothing measured** (`benchmarks/estimate_tps.py`); the model is crude and
assumes enough RAM.

- **The figures of the 3060 are probably too high.** The same simple model gives 26 tok/s for the IQ3_XXS file below, where 21 were measured.
- **All three cards for Muse** add nothing over 3060 + 2060 in this estimate. The third card is better used for a second model.
- **The target PC has one RTX 3060 and 16 GB RAM: run one model at a time, never both.** Two need 24 GB or more.
- **Qwen4 on the 2060, Muse on the 3060 + 1660:** [`configs/pools-rtx3060.json`](../configs/pools-rtx3060.json). It assumes card 0 = 2060,
  1 = 1660, 2 = 3060; check with `nvidia-smi -L` and change the numbers if needed.

```bash
bin/bun-engine rusting build                              # both models run on RustingStrata there (README.md, "Muse Glimmer 30B")
bin/bun-engine download muse
bin/bun-engine pool plan configs/pools-rtx3060.json       # check, starts nothing
bin/bun-engine pool up configs/pools-rtx3060.json         # needs Qwen4's engine too (rusting build)
```

Muse alone on the cards you choose, here 2 and 0: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,0 bin/bun-engine muse --ctx 16384`.
`--dflash` with Meta's draft model needs about 2 GB more, which a single 3060 does not have beside these files (for one card see
[`--fast`](#--fast-drafting-with-a-small-model)); with a second card not tested.

## One RTX 3060 alone

For the most tok/s on one card. Measured figures are those of [0xVirlx](https://github.com/0xVirlx/muse-glimmer-1.5-rtx3060-12gb) on a 3060 with
16 GB of RAM and an older llama.cpp. **Nobody has measured our build on a card.**

1. **The 3-bit file IQ3_XXS** ([AtomicChat](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF), 11.1 GB, Apache 2.0 and Meta's usage
   policy). All 52 layers fit the card; only the input embedding stays in RAM. Measured: **21 tok/s** without drafting. Its uploader reports
   the full model's top choice in 90 % of positions (Q4_K_M: 95 %), a test that does not compare with the ternary table above.
2. **A faster kernel** for IQ3_XXS and IQ3_S (`patches/llama.cpp/03`, ported from their patch, part of `llama build`): they measured **12 % more**
   on their llama.cpp. The sums are the same bits. Not measured on our newer one.
3. **Drafting from repeated text** (llama.cpp's `ngram-mod`): on by default for one user when no board computes layers, `--no-ngram` turns it
   off, no extra VRAM. They measured **146-202 tok/s on a code refactoring prompt** and 32-41 on their prose test, both with greedy sampling, but
   only 4 % more at temperature 1.0 (our default) while the model thinks at the highest effort. Expect the large gain only where it repeats text,
   such as rewriting a file.

```bash
bin/bun-engine llama build                     # also after an update: the kernel is a patch
bin/bun-engine download muse-iq3                    # 11.1 GB, checksum checked
export MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf
bin/bun-engine muse --ctx 16384 --dry-run           # check: "CPU     : feed-forward weights of 0 layers"
bin/bun-engine muse --ctx 16384
```

- **Keep other programs off the card.** Layers that do not fit run on the CPU, many times slower; the plan says so and names the programs.
- Less thinking gives an answer sooner (fewer tokens, not more per second): `bin/bun-engine muse -- --chat-template-kwargs
  '{"reasoning_effort":"low"}'`. The model's default is the highest effort; with `low` they passed 17 of their 18 test tasks.
- **Not taken over:** their mixed KV cache for a 256K window (we keep q4_0 everywhere) and their kernel for IQ2_S (no gain
  in their data).

### `--fast`: drafting with a small model

```bash
bin/bun-engine llama build
bin/bun-engine download muse-fast                   # 13.5 GB, checksums checked (--verify-only: only check the files)
CARDS=0 bin/bun-engine muse --fast --ctx 16384
```

- **What it takes:** ISTA-DASLab's [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (12.6 GB, about
  430 MiB smaller on the card than the file above; its authors report 99.7 % of the full model's score on their task average) and
  ARRANCORE's [small DFlash2 draft model](https://huggingface.co/ARRANCORE/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM) (0.9 GB). Both Apache 2.0.
- **Fits (estimate):** all layers and the draft model up to 64K on a free card, with about 11,400 MiB free or more. With less, for example with
  a desktop on the card, or at 128K and more, the draft model is left out so that no layer goes to the CPU; the plan says so.
- **Gain: not measured, and it depends on the text.** Other people report about 3x with a draft model on
  [two 3060s and a 4-bit file](https://udero.io/blog/running-muse-glimmer-15-30b-dflash-2-at-67-toks-with-576k-context-on-dual-rtx-3060-12gb),
  but on one 3060 with a 3-bit file 4x on one coding task and
  [no gain on average over agent tasks](https://www.alphaxiv.org/abs/2612.muse-glimmer-1-5-30b-speed-reports-dflash-2.pdf).
- **Compare on your own work:** `bin/bun-engine bench --runs 3` with `--fast`, then with `MUSE_MODEL` set to the same file without it.
  `DFLASH_N=8` drafts more tokens per step (default 4).

### `--draft-alpha`: draft length by confidence

```bash
bin/bun-engine llama build                                # once: patches/llama.cpp/05 and 06
CARDS=0 bin/bun-engine muse --fast --draft-alpha 2.2 --ctx 16384
```

Without it the draft model drafts 4 tokens each time. With it, it drafts up to 15 and the engine hands Muse only as many as the draft model is
sure of ([LibraSpec](https://arxiv.org/abs/2608.08721); 2.2 is the paper's value for DFlash, higher keeps longer drafts). The answers do not
change. It needs a draft model, so it does nothing at 128K and more, where `--fast` leaves the draft out. **Gain: not measured.** The paper
reports about 10 % over plain DFlash on Qwen3, on data-centre GPUs.

### `--lookup`: drafts from files and earlier requests

```bash
CARDS=0 bin/bun-engine muse --ctx 16384 --lookup ~/code/my-project           # several folders: A:B
```

`ngram-mod` (on by default) copies from the running chat once 24 tokens match. The draft store of [AgSpec](https://arxiv.org/abs/2610.01108)
also copies from the files of these folders, from reference texts (`--lookup-text FILE`, such as logs of earlier agent runs) and from earlier
requests (`--lookup-session` for those alone). It asks for 4 matching tokens, or 8 when a draft model is loaded. The answers do not change.
No extra video memory. **Gain: not measured**; for Strata, a replay saved only 1-6 % of the steps on code edits ([docs/lookup.md](lookup.md)).
What is left out of folders, and why not to share such a server between people who must not see each other's text:
[docs/lookup.md](lookup.md#what-it-keeps-in-memory).

`tests/bantam/muse_draft_check.py` runs both options with tiny random models on the CPU: same tokens as llama.cpp alone, drafts from a project
file and from an earlier request, secret and hidden files left out. Not tested: the real files, CUDA, any speed.

## Muse on Strata

Muse also runs on the Muse Glimmer engine of [Strata](https://github.com/Niko1221/Strata), at the commit that `strata setup` pins. It is here to be
compared with llama.cpp, which stays the default. **Nothing of it has run on a card.**

```bash
bin/bun-engine download muse-fast           # the 3-bit file (12.6 GB), if it is not there yet
bin/bun-engine strata setup --muse          # Strata's installer: its engine (about 600 MB with CUDA 13, 900 MB with CUDA 12) and tokenizer; your model file stays where it is
bin/bun-engine start muse --strata          # or bin/bun-engine muse --strata; OpenAI API on 127.0.0.1:8080
```

- **Files:** the IQ3_XXS file of `download muse-fast` (the default), or Meta's Q4_K file of `download muse-q4k` with `MUSE_MODEL` set to it (set up each
  file once). **Not the ternary files:** Strata's engine does not read TQ1_0. They run on llama.cpp.
- **One card,** no boards: `--main N`, else the card in `CUDA_VISIBLE_DEVICES` (with `CUDA_DEVICE_ORDER=PCI_BUS_ID`), else the fastest.
- **Options:** `--ctx` (16384), `--kv` (left out: Strata chooses for the card; or `auto`, `fp16`, `q8_0`, `q5_0`, `q4_1`, `nvfp4`, `q4_0`),
  `--parallel N` (`muse --strata` also takes `--users N`), `--draft off`, `--set NAME=VALUE`, `--port`, `--dry-run`. `--fast`, `--dflash`,
  `--lookup`, `--kv-host` and `--mmproj` belong to llama.cpp.
- **Memory on a 12 GB card, by Strata's own estimate:** the files do not fit whole. About 0.7 GiB of the IQ3_XXS file, or 3.5 GiB of Q4_K, stays
  in RAM, and those feed-forward layers run there. Strata's setup warns that 16 GB of RAM is little; that warning is about its large Qwen models.
- **Drafting:** the engine drafts from text that came up before; with these files it uses no draft model on a 12 GB card.
- **Driver:** below 580 setup takes the CUDA 12 engine (575.51 or newer).
- **Compare:** after the setup, `bin/bun-engine measure muse` also has the row "3-bit in Strata" (and "Q4_K in Strata"), with the same three
  questions.

## What the planner chooses by itself

The KV cache is `q4_0`, the smallest type (less precise; `--kv q8_0` or `f16` for more). Without boards and `--ub`, the first of these
with all layers on the GPUs, else the one with the most there: `--ub 512`, `--ub 256`, `--ub 256` with the input embedding in RAM, then
`--ub 128` with it, and last `--ub 32`, taken only if it gets every layer onto the GPUs. Smaller `--ub` reads a prompt more slowly. With
weights in RAM the model is loaded with `--load-mode none`, in 2 MB pages (nothing to reserve).

### One RTX 3060 and IQ3_XXS: what fits

| Context | 11,900 MiB free (no desktop) | 11,200 MiB free (desktop on the card) |
|---:|---|---|
| 16K | all 52 layers, `--ub 512` | all 52, `--ub 512` |
| 64K | all 52, `--ub 512` | all 52, `--ub 256` |
| 256K | all 52, `--ub 128`, embedding in RAM, 63 MiB spare | **5 layers on the CPU**: free the card |

**Estimates, not measured:** the planner with llama.cpp's memory estimate, made on the CPU for a file with the released sizes and no weights.
CUDA's buffers can differ. Each layer on the CPU adds about 10 ms per token (estimate at 15 GB/s).

At 256K on this card, [0xVirlx](https://github.com/0xVirlx/muse-glimmer-1.5-rtx3060-12gb) measured 24.5 tok/s at the highest reasoning effort and
35 on prose with greedy sampling (his live server, older llama.cpp, his kernel). Ours is not measured.

`--dry-run` prints where the memory goes (`VRAM    :`), and `--plan-compare` the result for every KV type and buffer size:

```bash
bin/bun-engine muse --ctx 262144 --dry-run
bin/bun-engine muse --ctx 262144 --plan-compare
bin/bun-engine bench --runs 3 --json muse.json       # the running server: tok/s, drafts accepted
```

### `--kv-host`: the big part of the KV cache in RAM

```bash
bin/bun-engine llama build                                # once: patches/llama.cpp/04
CARDS=0 bin/bun-engine muse --ctx 262144 --kv-host
```

Muse has 39 layers with a sliding window of 2048 tokens and 13 that look at the whole conversation. At 256K their `q4_0` caches hold 27 and
937 MiB. `--kv-host` puts the 937 MiB in RAM and computes the attention of those 13 layers on the CPU; the answers are the same.

- **Fits (estimate):** at 256K with 11,200 MiB free all 52 layers then stay on the card; without it 5 go to the CPU.
- **Speed: not measured.** The CPU reads the cache of those layers for every token, so it gets slower as the conversation grows: at a full
  window at least 30 ms per token (937 MiB at 30 GB/s). Compare with and without (`bin/bun-engine bench --fill 30000`).

llama.cpp alone has `--cache-type-k-swa` / `--cache-type-v-swa` with the same patch: own types for the sliding-window layers. Left unset they
follow `--kv`, so everything is `q4_0`.

### Not taken over

- **The four KV compression methods** of issue 5. None makes a token on one card faster unless it keeps a layer on the GPU, and `--kv-host`
  frees the same memory without changing answers.
  - [SnapKV](https://arxiv.org/abs/2404.14469) and [FastKV](https://arxiv.org/abs/2502.01068) drop the parts of a prompt that the current
    question does not look at. The next question of a chat or coding agent would have to read the whole prompt again.
  - [ShadowKV](https://arxiv.org/abs/2410.21465) and [InfiniGen](https://arxiv.org/abs/2406.19707) keep everything in RAM and fetch parts of
    it. They need a decomposition of keys or weights and a new attention kernel in llama.cpp.
- **[ReTopK](https://arxiv.org/abs/2607.27692)** (issue 7): not built. Its "3.07x faster at 128K for 0.5 % worse perplexity" is measured against
  exact Top-K attention, which itself already changes answers. Against full attention, which we use, the paper's table gives 4.4 % worse
  perplexity at 128K and a needle-in-a-haystack score of 53 instead of 93 (64K: 93 instead of 98.5), and it is slower than full attention at 16K.
  It also needs an own attention kernel.
- **DFlash2 as default:** its gain is unmeasured here and the file above has no room for it; it is opt-in (`--dflash`, `--fast`).

## Q4_K with the boards

```bash
bin/bun-engine llama build                    # llama.cpp that knows the model, and the FPGA plugin for it
bin/bun-engine download muse-q4k                   # Meta's Q4_K file, 15.7 GB
export MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
CARDS=4 bin/bun-engine muse --dry-run              # shows the plan
CARDS=4 bin/bun-engine muse --ctx 16384            # OpenAI API on 127.0.0.1:8080; CARDS=0: GPUs + CPU
bin/bun-engine download muse-dflash                # optional: draft model, 1.9 GB of VRAM; then add --dflash and compare with "bench"
```

`MUSE_MODEL=/path/file.gguf` runs another file. The boards take only layers whose three feed-forward tensors are Q4_K; Q4_K_S fits, in
Q4_K_M a part of the layers. Image input: `--mmproj FILE` (the vision encoder runs on the CPU). Meta's sampling settings are the default.

## What runs where

- **GPUs:** attention, KV cache and output, plus as many feed-forward layers as fit.
- **Boards:** the other feed-forward layers. All boards work on the same layer, each on its own rows.
- **CPU:** a share of the rows of the boards' layers, computed while the boards compute theirs, and whole layers that fit nowhere else.
  With the boards alone, one holds 18 layers, two 37, three or more all 52. A CPU share makes room for more.

Here the boards do useful work even for one chat: they replace slow CPU memory, not fast GPU memory.

### The CPU's share

`--cpu-rows F` sets the share (0 to 0.9; 0 = boards only). The default comes from a simple speed model: boards read one word per cycle and
channel at 175 MHz, the CPU works through its weights at the speed that is measured at every start (0.2 s). The share with the shortest time wins, usually the one where both finish
together. With one board it is large enough that all remaining layers fit.

- `bin/bun-engine cpu-speed` prints that speed, `--cpu-bw GB/S` replaces it. Without the measuring tool (old build) 15 GB/s are assumed.
  Too low only leaves the CPU waiting; too high makes the boards wait, and then a share can be slower than none.
- The CPU's rows stay in RAM, 0.8 to 2.2 GB in the table below, more with a faster CPU. The plan prints how much.
- With `--dflash` a step has several tokens. 1 to 4 cost the boards the same time but not the CPU, so the speed is measured with that many
  tokens and the share gets smaller.

## Expected speed

For the Q4_K file. **Estimates, nothing measured** (`benchmarks/estimate_tps.py`): RTX 2060 + GTX 1660, 16K, no draft model.

| Boards | Layers on GPUs / boards / CPU alone | Boards only (`--cpu-rows 0`) | CPU share (default) | With the CPU share |
|---:|---:|---:|---:|---:|
| 0 | 28 / 0 / 24 | 3-5 tok/s | - | - |
| 1 | 28 / 24 / 0 (without share: 28 / 18 / 6) | 3-4 tok/s | 41 % | 5 tok/s |
| 2 | 28 / 24 / 0 | 5-6 tok/s | 26 % | 7 tok/s |
| 3 | 28 / 24 / 0 | 7 tok/s | 19 % | 8 tok/s |
| 4 | 28 / 24 / 0 | 8-9 tok/s | 15 % | 9 tok/s |

- The last column assumes a CPU with 15 GB/s. With 30 GB/s the same model gives 6 / 8 / 9 / 10 tok/s for 1 / 2 / 3 / 4 boards. The fewer boards, the
  more the share helps.
- Without the share, one board is no faster than a good CPU.
- `--dflash` can help more here than with Qwen4, because a board computes 1 to 4 tokens in the same time. It also takes VRAM from about
  8 layers. Not estimated.
- Qwen4-35B-A3B stays several times faster on this hardware.

## Several users

```bash
CARDS=4 bin/bun-engine muse --users 4 --ctx 65536        # 4 answers at a time; --ctx is shared: 16,384 tokens each
CARDS=4 bin/bun-engine serve --muse --users 4            # a key per person, --ctx is per person (README.md, "Several people")
```

A board computes 1 to 4 tokens in the same time, so answers that run together share its passes over the weights. A dense model gains most from that.
Each answer is slower than alone; the total is higher ([estimates](../README.md#several-users-what-could-be-done)). Every user needs own KV cells on the
GPUs, so the boards get more layers. With `serve`, a long prompt of one user does not stall the others (needs a fresh `llama build`).

## How the boards compute it

`third_party/tritfabric/host/src/bantam/dense_ffn.cpp`, no new bitstream. The core has two limits for Q4_K: at most 4,096 columns, and activation rows in whole
32-byte beats, i.e. columns in steps of 2,048. So the matrices are cut into column segments, the last one padded with zeros, and the host
adds the partial sums. The padding costs 16 % of the boards' time and memory.

The CPU's share is the end of the gate and up rows and the end of each half of the down rows. The boards get their jobs first, then the
CPU starts on its rows of the same tokens. `muse.py` passes the share as `BUN_ENGINE_FFN_CPU_ROWS`.

Every weight is read back once after the upload, so loading takes longer than without boards.

## Tested

| Check | Result |
|---|---|
| `test_dense_ffn`: 1 to 4 simulated boards, CPU shares 0, 0.2 and 0.5, vs. the host's Q4_K kernels; real matrix sizes with 1 and 3 boards, shares 0 and 0.21 | equal up to rounding |
| `tests/bantam/muse_check.py`: 5 random layers of real size, 2 stand-in GPUs, vs. llama.cpp alone: 1 board (share 0.41), 2 (0 and 0.26), 4 (0.5), all simulated | 16 of 16 tokens |
| `tests/bantam/iq3_kernel_check.py`: the new IQ3 kernel code against llama.cpp's, compiled for the CPU: 200,000 random blocks x 8 x each type | equal bits |
| `muse_check.py --users 3`: three prompts at the same time on 2 simulated boards, each against llama.cpp answering it alone; with and without the equal time split | 48 of 48 tokens |
| `muse_check.py`: the time per layer (`BUN_ENGINE_TRACE`, [benchmarking](benchmarking.md#time-per-layer-on-the-boards-path)), one line per layer and pass on the boards | 56 of 56 lines |
| `muse_check.py --fault fail` / `hot`: a simulated board reports errors or 110 °C in the middle of an answer ([emergency stop](bantam.md#emergency-stop)) | the request and the next one end in "Compute error", no tokens |

**Not tested:** the real model file, CUDA, real boards, `--dflash`, `--mmproj`, any speed.

## Experts of UD-IQ3_XXS on real boards

The 32-byte rule also hit the older path for ordinary Qwen4 quants (`kquant_experts.cpp`): 512-column down matrices make 584-byte rows, which
`tf_matrix_core.sv` refuses (`row_bytes[4:0] != 0` gives `ERR_BAD_SHAPE`). Now four experts share one 2,048-column matrix
([layout](bantam.md#ud-iq3_xxs-and-other-ordinary-quants)). **Fixed in simulation, not tested on a real board.** The simulator applies the rule to every
path; the switch that turned it off is gone. Price: with 3 boards the experts take an estimated 10.6 instead of 7.6 ms per token.
