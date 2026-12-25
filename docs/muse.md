# Muse Glimmer 1.5 30B on GPUs + FPGAs

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is a **dense** model: 52 layers, 6,656 wide, feed-forward
size 19,968. It has no experts, so every token reads all weights (15.7 GB as Q4_K). Two 6 GB cards hold a bit more than half of them.

## The model files

The main model is HCHs' **ternary hybrid** ([model page](https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF);
[pure](https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF); Apache 2.0 and Meta's usage policy). We download the
**TQ1_0 repack**: a standard type that the llama.cpp of `build-fast` computes in CUDA, so their llama.cpp fork is not needed.

| `download` | Feed-forward weights | Size | Perplexity (lower is better) | KLD to official |
|---|---|---:|---:|---:|
| `muse` (default) | gate and up ternary, down 4 bit | 11.7 GB | 9.25 | 0.503 |
| `muse-ternary` | all ternary | 8.8 GB | 16.93 | 1.178 |
| `muse-q4k` (for boards) | 4 bit | 15.7 GB | 6.3 | 0 |

The quality numbers are the authors' (WikiText-2, state of December 2026), not ours. Both ternary files answer worse than Q4_K, **the pure
one much worse**.

```bash
scripts/bantam.sh build-fast
scripts/bantam.sh download muse
scripts/bantam.sh muse --ctx 16384
```

- **Boards:** not usable with the ternary files; `muse.py` gives them Q4_K layers only.
- **Speed** (`scripts/estimate_tps.py`), RTX 2060 + GTX 1660: hybrid 9-12 tok/s, pure about 23. Estimates; nobody has measured CUDA's ternary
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

tok/s, 16K, no draft model, no boards. **Estimates, nothing measured** (`scripts/estimate_tps.py`); the model is crude and
assumes enough RAM, so with 16 GB expect less.

- **All three cards for Muse** add nothing over 3060 + 2060 in this estimate. The third card is better used for a second model.
- **16 GB RAM (the target PC): do not run both models at once.** Delete one pool from the file, or use 24 GB or more.
- **Qwen4 on the 2060, Muse on the 3060 + 1660:** [`configs/pools-rtx3060.json`](../configs/pools-rtx3060.json). It assumes card 0 = 2060,
  1 = 1660, 2 = 3060; check with `nvidia-smi -L` and change the numbers if needed.

```bash
scripts/bantam.sh build-fast
scripts/bantam.sh download muse
scripts/bantam.sh pools plan configs/pools-rtx3060.json   # check, starts nothing
scripts/bantam.sh pools up configs/pools-rtx3060.json     # needs Qwen4 set up too (strata setup)
```

Muse alone on the cards you choose, here 2 and 0: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,0 scripts/bantam.sh muse --ctx 16384`.
`--dflash` may fit the 3060 as well; not estimated, not tested.

## Q4_K with the boards

```bash
scripts/bantam.sh build-fast                       # llama.cpp that knows the model, and the FPGA plugin for it
scripts/bantam.sh download muse-q4k                # Meta's Q4_K file, 15.7 GB
export MUSE_MODEL=$PWD/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
CARDS=4 scripts/bantam.sh muse --dry-run           # shows the plan
CARDS=4 scripts/bantam.sh muse --ctx 16384         # OpenAI API on 127.0.0.1:8080; CARDS=0: GPUs + CPU
scripts/bantam.sh download muse-dflash             # optional: draft model, 1.9 GB of VRAM; then add --dflash and compare with "bench"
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

- `scripts/bantam.sh cpu-speed` prints that speed, `--cpu-bw GB/S` replaces it. Without the measuring tool (old build) 15 GB/s are assumed.
  Too low only leaves the CPU waiting; too high makes the boards wait, and then a share can be slower than none.
- The CPU's rows stay in RAM, 0.8 to 2.2 GB in the table below, more with a faster CPU. The plan prints how much.
- With `--dflash` a step has several tokens. 1 to 4 cost the boards the same time but not the CPU, so the speed is measured with that many
  tokens and the share gets smaller.

## Expected speed

For the Q4_K file. **Estimates, nothing measured** (`scripts/estimate_tps.py`): RTX 2060 + GTX 1660, 16K, no draft model.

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
CARDS=4 scripts/bantam.sh muse --users 4 --ctx 65536     # 4 answers at a time; --ctx is shared: 16,384 tokens each
CARDS=4 scripts/bantam.sh serve --muse --users 4         # a key per person, --ctx is per person (INSTALLATION.md, "Several people")
```

A board computes 1 to 4 tokens in the same time, so answers that run together share its passes over the weights. A dense model gains most from that.
Each answer is slower than alone; the total is higher ([estimates](../PLAN.md#several-users-what-could-be-done)). Every user needs own KV cells on the
GPUs, so the boards get more layers. With `serve`, a long prompt of one user does not stall the others (needs a fresh `build-fast`).

## How the boards compute it

`host/src/bantam/dense_ffn.cpp`, no new bitstream. The core has two limits for Q4_K: at most 4,096 columns, and activation rows in whole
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
| `muse_check.py --users 3`: three prompts at the same time on 2 simulated boards, each against llama.cpp answering it alone; with and without the equal time split | 48 of 48 tokens |

**Not tested:** the real model file, CUDA, real boards, `--dflash`, `--mmproj`, any speed.

## Experts of UD-IQ3_XXS on real boards

The 32-byte rule also hit the older path for ordinary Qwen4 quants (`kquant_experts.cpp`): 512-column down matrices make 584-byte rows, which
`tf_matrix_core.sv` refuses (`row_bytes[4:0] != 0` gives `ERR_BAD_SHAPE`). Now four experts share one 2,048-column matrix
([layout](bantam.md#ud-iq3_xxs-and-other-ordinary-quants)). **Fixed in simulation, not tested on a real board.** The simulator applies the rule to every
path; the switch that turned it off is gone. Price: with 3 boards the experts take an estimated 10.6 instead of 7.6 ms per token.
