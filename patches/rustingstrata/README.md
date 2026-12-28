Our changes to [RustingStrata](https://github.com/RustingStudio/RustingStrata) 1.9.1 by Vasyl Trefilov (RustingStrata License 1.0,
`LICENSE-RustingStrata`; the patches are under the same licence), applied to the commit that the submodule `third_party/rustingstrata` records.
`rusting build` compiles with them.

| patch | switch | from |
|---|---|---|
| 01 | `STRATA_DRAFTBRIDGE=1` (`rusting run --bridge`): MTP drafts merged with what followed the same words earlier; `STRATA_SPECFIT=1` (`--specfit`): checks only as many drafts as pay off | ours; [DraftBridge](https://arxiv.org/abs/2612.23924), [SpecFit](https://arxiv.org/abs/2610.15417) |
| 02 | `STRATA_SAVED_HOST=1` (`rusting run` sets it on a card of 8 GB or less): the saved copy of the recurrent state, about 66 MB, is in RAM, so 1.9.1 places as many experts as 1.9.0 | ours; the cause: [upstream issue 656](https://github.com/RustingStudio/RustingStrata/issues/656) |
| 03 | `STRATA_LEND_PREFILL=1`: the buffer for reading prompts holds experts while a reply is written. One chat, a fixed `--chunk`. `STRATA_LEND_CHECK=1` compares the lent experts with the model file | [eiselems `e7a31c79`](https://github.com/eiselems/RustingStrata/commit/e7a31c79), adapted |
| 04 | `STRATA_CPU_PREFETCH=1`: the thread that asks the SSD for experts starts before the CPU threads are pinned, so it does not share a core with one of them; `0`: no such thread | after [helton-godoy `3f899655`](https://github.com/helton-godoy/RustingStrata/commit/3f899655) |
| 05 | `STRATA_EXPERT_TIERING=1`: experts that are in RAM are computed while the SSD reads the others; the sums keep their order | ours; idea: [Expert Tiering](https://arxiv.org/abs/2612.15161) |
| 06 | `STRATA_TURING_I8=1`, RTX 20 only: prompts in int8 on the tensor cores; rounds them as on a GTX 16 or RTX 30 | after [st0rer `6cc03181`](https://github.com/st0rer/RustingStrata/commit/6cc03181), written anew |
| 07 | `STRATA_COPRUNE=1` or `CORE,LEAST[,STAY]` (3,0.18,1), **changes answers**: while drafts are checked, weak experts that are not on the card are left out | ours; [LuckySpec](https://arxiv.org/abs/2612.19204), [AcceptMoE](https://arxiv.org/abs/2608.02989) |
| 08 | `STRATA_CACHE_DRAFT=N` (1-8): without `--mtp`, drafts by the experts on the card alone. `STRATA_ROUTE_NEAR=F` (above 1), **changes answers**: experts on the card count F times. `STRATA_SPECFIT=1` now also shortens drafts from the context and stops drafting early | ours; [CCAMoE](https://arxiv.org/abs/2611.28550), [CECAR](https://arxiv.org/abs/2611.20119), [PSR](https://arxiv.org/abs/2610.34721), [EVICT](https://arxiv.org/abs/2605.00342) |
| 09 | `STRATA_KV_BLOCK_CACHE=MIB`: with the window in RAM, the blocks that the search picks stay on the card | after [helton-godoy `4cfd12d8`](https://github.com/helton-godoy/RustingStrata/commit/4cfd12d8), written anew; [PSA](https://arxiv.org/abs/2612.40067) |
| 10 | `STRATA_CARD_KV_GROW=1`: with the window in RAM, two buffers on the card (about 270 MB each at 256K, `--kv q8`) start with room for 32K tokens and grow with the chat; until then experts use the room. One chat, a fixed `--chunk` | ours |
| 11 | `STRATA_SWAP_DEFER=1`: experts change places beside the next token. `STRATA_PLE_WILLNEED=1`: a token's rows of the n-gram table are asked from the SSD at once | after [eiselems `9c9cfa1c`](https://github.com/eiselems/RustingStrata/commit/9c9cfa1c), two of its points |

`rusting run --set NAME=VALUE` turns one on; `rusting tune` tries all of them and keeps what is faster. The two that change the answers it only reports.

**Checked without a card:** the engine's own tests (664 passed), every kernel compiled for a GTX 16 and an RTX 20 (NVRTC), and the kernels of 06 to 09 run on the
CPU: `python3 tests/bantam/rusting_kernels_check.py`. That says nothing about speed.

Off unless asked, never run on a card. The version is held on purpose: see AGENTS.md, "Engines".

Uses RustingStrata by Vasyl Trefilov.
