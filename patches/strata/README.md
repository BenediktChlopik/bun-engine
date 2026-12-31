Our changes to [Strata](https://github.com/Niko1221/Strata) (MIT, `LICENSE-Strata`; code from forks keeps that licence),
applied in order to the commit that the submodule `third_party/strata` records. `strata build` compiles with all of them.
A switch is off unless named; `strata tune --own` tries the ones that fit the card. None has been measured by us.

| patch | switch | cards | from |
|---|---|---|---|
| 01 | `STRATA_I8_MMA=1`: prompt experts of the K-quant layers on the int8 tensor cores (nothing for 3-bit files) | sm_86 (RTX 30) | NentoR, out of `persano/dangerous-strata` (`64663e549`) |
| 02 | `STRATA_HC_Q8_UP32=1`: hyper-connection read of the draft check with 32 columns a block | sm_86 | NentoR, same source |
| 03 | `STRATA_Q8_HOIST=1`: several Q8_0 rows per load of the activations (on by default in the fork, not here) | sm_80 on | RubenTorney, same source |
| 04 | draft store: drafts also from earlier requests and files (`strata run --lookup`) | any | ours |
| 05 | the Muse Glimmer 1.5 engine sources | RTX 30 (sm_86) | `alesha-pro/strata`, branch `muse-glimmer15-sm86` |
| 06 | `STRATA_DRAFTBRIDGE=1`: MTP drafts merged with what followed the same words earlier (arXiv 2612.23924) | any | ours |
| 07 | `STRATA_PA_F16=1`: prompt attention in fp16 on the CUDA cores, int8 window | GTX 16 (sm_75 without tensor cores) | ours; the idea is RustingStrata's (PR #152) |
| 08 | build option `STRATA_TU11X_MMA` (`strata build` sets it on a GTX 16): the prompt kernels' MMA instructions on the CUDA cores | GTX 16 | ours, after RustingStrata's `mma16816` (`LICENSE-RustingStrata`) |
| 09 | `STRATA_BF16_F32=1`: the prompt's BF16 products (hyper-connections) through FP32, as Strata does on a GTX 10 | GTX 16, only in a build with 08's option or a CUDA 12 toolkit | ours |
| 10 | the server's line "reading the prompt" also moves on inside a piece, estimated; always on, also with the ready-made engine | any | ours |
| 11 | `STRATA_PF_FUSED_ROUTES=1`: the expert cache's warm-up after a prompt also counts the layers whose prompt experts ran on the fused kernels | RTX 20; RTX 30 only where the prompt takes those kernels; no effect on a GTX 16 | ours; the idea is from `KyokoTanaami/strata-relic` |

01-03: their authors call them exact. Here they are only compiled (sm_86, and the changed files for sm_75 too); `strata check`
compares the answers with and without them.

07 is not bit-identical. It was run on the CPU against FP64 (`tests/strata_f16_check.py`) and compiled for sm_75, never run on
a GPU. Without a patch, `STRATA_PROMPT_ATTN_OLD=1` also keeps the prompt attention off the tensor-core instructions (FP32);
`strata tune` tries both on a GTX 16.

08 covers every tensor-core instruction of the prompt kernels (f16 and int8). The header was run on the CPU against plain
matrix products (`tests/strata_tu11x_check.py`); the whole engine builds with nvcc for sm_75. Never run
on a GPU by us; 09 neither (`strata tune --prompt` tries it). `STRATA_TU11X_MMA=0 bin/bun-engine strata build` builds without it, to compare.

`STRATA_EXPERIMENTAL_SM60` in 09 and in `scripts/launchers/strata_lookup.py` is Strata's own name for a switch that its setup sets for every CUDA 12 toolkit. It does
not make sm_60 code: the architecture is `CMAKE_CUDA_ARCHITECTURES` (sm_75 for a GTX 16). The name stays, so that the patches fit the next Strata.

11: Strata learns which experts a prompt used only from the layers that group them on the CPU. On an RTX 20 it reads our 3-bit
Qwen4 with the fused kernels by default (by the source), so those layers were left out; a long prompt read layer by layer
already counts them all. Up to 32K tokens of a read, one card. Which experts stay on the card can differ, so answers need not
be bit-equal. The speed is not measured; `strata tune` does not try it: `bin/bun-engine strata run --own --set STRATA_PF_FUSED_ROUTES=1`.

Uses RustingStrata by Vasyl Trefilov.

Left out on purpose: `STRATA_HC_FAST` (the fork declares it, its GPU code is gone), `STRATA_MMVQ_IL_861` (cards with 80 or more
compute units, an RTX 3060 has 28), the sign trick of Strata PR 8517 (the pinned engine does the same on sm_75 and sm_86),
the AVX2 kernel of Strata PR 8693 (it speeds up 4-bit and 5-bit experts, not the 3-bit files used here), LoRA code.
