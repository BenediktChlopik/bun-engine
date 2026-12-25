# Decision 0008: 3-bit quants first (Qwen4 and Muse)

- **Date:** 2026-12-25
- **Status:** accepted
- **Changes:** the priority set by 0006. The ternary engine stays in the tree and keeps its tests.

## Decision

New work goes to 3-bit GGUF files first:

| Model | Main file | What runs it today |
|---|---|---|
| Qwen4-35B-A3B | Unsloth UD-IQ3_XXS (~28 GB with the n-gram table) | Strata on the GPUs (main path); llama.cpp with the boards; the new FPGA core (simulated only) |
| Muse Glimmer 1.5 30B | Unsloth UD-IQ3_XXS (about 13 GB, reported) | llama.cpp on GPUs and CPU. **The boards cannot take it yet**: they need Q4_K feed-forward layers |

Secondary: AitherZeal (ternary) with the host engine `host/`, today's ternary bitstream core and the board server of `dual`; Muse as Q4_K when the boards are to help.

## What this does not change

- The host engine `host/` and `tritfabric_server` load only AitherZeal. They cannot run a 3-bit file.
- On today's bitstream, 3-bit experts run on the Q4_K engine after conversion ([bantam.md](../bantam.md)).
- Nothing has run on a real GPU, board or model file in this Linux fork.

## Open work

1. LuckySpec in Strata ([plan](../../PLAN.md)).
2. Muse 3-bit on the boards, for example by converting feed-forward weights to Q4_K at upload. Needs more board memory than the file; not designed.
