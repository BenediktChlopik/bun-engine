# Muse Glimmer 1.5 30B on GPUs + FPGAs

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is a **dense** model: 52 layers, 6,656 wide, feed-forward
size 19,968. It has no experts, so every token reads all weights (15.7 GB as Q4_K). Two 6 GB cards hold a bit more than half of them.

```bash
scripts/bantam.sh build-fast                       # llama.cpp that knows the model, and the FPGA plugin for it
scripts/bantam.sh download muse                    # Meta's Q4_K file, 15.7 GB
CARDS=4 scripts/bantam.sh muse --dry-run           # shows the plan
CARDS=4 scripts/bantam.sh muse --ctx 16384         # OpenAI API on 127.0.0.1:8080; CARDS=0: GPUs + CPU
scripts/bantam.sh download muse-dflash             # optional: draft model, 1.9 GB of VRAM; then add --dflash and compare with "bench"
```

`MUSE_MODEL=/path/file.gguf` runs another file. The boards take only layers whose three feed-forward tensors are Q4_K; Q4_K_S fits, in
Q4_K_M a part of the layers. Image input: `--mmproj FILE` (the vision encoder runs on the CPU). Meta's sampling settings are the default.

## What runs where

- **GPUs:** attention, KV cache and output, plus as many feed-forward layers as fit.
- **Boards:** the other feed-forward layers. All boards work on the same layer, each on its own rows.
- **CPU:** what fits neither. One board holds 18 layers, two 37, three or more all 52.

Here the boards do useful work even for one chat: they replace slow CPU memory, not fast GPU memory.

## Expected speed

**Estimates, nothing measured** (`scripts/estimate_tps.py`): RTX 2060 + GTX 1660, 16K, no draft model.

| Boards | Layers on GPUs / boards / CPU | tok/s |
|---:|---:|---:|
| 0 | 28 / 0 / 24 | 3-5 |
| 1 | 28 / 18 / 6 | 3-4 |
| 2 | 28 / 24 / 0 | 5-6 |
| 3 | 28 / 24 / 0 | 7 |
| 4 | 28 / 24 / 0 | 8-9 |

- One board is no faster than a good CPU. From two on it pays off.
- `--dflash` can help more here than with Qwen4, because a board computes 1 to 4 tokens in the same time. It also takes VRAM from about
  8 layers. Not estimated.
- Qwen4-35B-A3B stays several times faster on this hardware.

## How the boards compute it

`host/src/bantam/dense_ffn.cpp`, no new bitstream. The core has two limits for Q4_K: at most 4,096 columns, and activation rows in whole
32-byte beats, i.e. columns in steps of 2,048. So the matrices are cut into column segments, the last one padded with zeros, and the host
adds the partial sums. The padding costs 16 % of the boards' time and memory.

Every weight is read back once after the upload, so loading takes longer than without boards.

## Tested

| Check | Result |
|---|---|
| `test_dense_ffn`: 1 to 4 simulated boards vs. the host's Q4_K kernels, real matrix sizes | equal up to rounding |
| `tests/bantam/muse_check.py`: 5 random layers of real size, 2 stand-in GPUs, 2 and 4 simulated boards vs. llama.cpp alone | 16 of 16 tokens |

**Not tested:** the real model file, CUDA, real boards, `--dflash`, `--mmproj`, any speed.

## Known issue: experts of UD-IQ3_XXS on real boards

The 32-byte rule also hits the older path for ordinary Qwen4 quants (`kquant_experts.cpp`). Its down matrices have 512 columns, which makes
584-byte rows. `tf_matrix_core.sv` refuses that (`row_bytes[4:0] != 0` gives `ERR_BAD_SHAPE`), and
[its README](../fpga/rtl/core/README.md) asks for 32-byte aligned rows. The simulator did not check this rule, so all earlier tests passed.
Expect UD-IQ3_XXS with boards to stop with an error on real hardware until this path is changed. Not affected: AitherZeal, Muse, and
everything without boards.

The simulator now applies the rule everywhere except in that path (`MockOptions::strict_act_rows`).
