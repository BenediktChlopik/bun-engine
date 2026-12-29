# Decision 0008: 3-bit quants first (Qwen4 and Muse)

- **Date:** 2026-12-25
- **Status:** accepted
- **Update (2026-12-25, owner):** the Muse target is now HCHs' ternary hybrid (TQ1_0), not UD-IQ3_XXS ([files](../muse.md#the-model-files)).
- **Update (2026-12-29, owner):** RustingStrata is the standard engine for both models; llama.cpp (`--llama`) and Strata (`--engine strata`) stay.
- **Changes:** the priority set by 0006. The ternary engine stays in the tree and keeps its tests.

## Decision

New work goes to 3-bit GGUF files first:

| Model | Main file | What runs it today |
|---|---|---|
| Qwen4-35B-A3B | Unsloth UD-IQ3_XXS (~28 GB with the n-gram table) | RustingStrata on the GPUs (main path), Strata as the other way; llama.cpp with the boards; the new FPGA core (simulated only) |
| Muse Glimmer 1.5 30B | HCHs ternary hybrid, TQ1_0 (11.7 GB) | RustingStrata (never run with it), llama.cpp on GPUs and CPU. **The boards cannot take it yet**: they need Q4_K feed-forward layers |

Secondary: AitherZeal (ternary) with the host engine `third_party/tritfabric/host/`, today's ternary bitstream core and the board server of `dual`; Muse as Q4_K when the boards are to help.

## What this does not change

- The host engine `third_party/tritfabric/host/` and `bun-engine-server` load only AitherZeal. They cannot run a 3-bit file.
- On today's bitstream, 3-bit experts run on the Q4_K engine after conversion ([bantam.md](../bantam.md)).
- We have run nothing on a real GPU or board ourselves. A user has: [measured results](../results.md).

## Open work

1. LuckySpec in Strata ([#75](https://github.com/BenediktChlopik/bun-engine/issues/75)).
2. Muse ternary on the boards, for example by repacking TQ1_0 to the core's PTQ1_0 at upload; not designed or verified.
