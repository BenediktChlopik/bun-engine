Our changes to [RustingStrata](https://github.com/RustingStudio/RustingStrata) 1.9.1 by Vasyl Trefilov (RustingStrata License 1.0,
`LICENSE-RustingStrata`; the patches are under the same licence), applied to the commit that the submodule `third_party/rustingstrata` records.
`rusting build` compiles with them. The guide to them, with what overlaps and how each was checked: [RUSTING_PATCHES.md](../../RUSTING_PATCHES.md).

| patch | switch | from |
|---|---|---|
| 01 | `STRATA_DRAFTBRIDGE=1` (`rusting run --bridge`): MTP drafts merged with what followed the same words earlier; `STRATA_SPECFIT=1` (`--specfit`): checks only as many drafts as pay off | ours; [DraftBridge](https://arxiv.org/abs/2612.23924), [SpecFit](https://arxiv.org/abs/2610.15417) |
| 02 \* | `STRATA_SAVED_HOST=1`: the saved copy of the recurrent state, about 66 MB, is in RAM, so 1.9.1 places as many experts as 1.9.0 | ours; the cause: [upstream issue 656](https://github.com/RustingStudio/RustingStrata/issues/656) |
| 03 | `STRATA_LEND_PREFILL=1`: the buffer for reading prompts holds experts while a reply is written. One chat, a fixed `--chunk`. `STRATA_LEND_CHECK=1` compares the lent experts with the model file | [eiselems `e7a31c79`](https://github.com/eiselems/RustingStrata/commit/e7a31c79), adapted |
| 04 | `STRATA_CPU_PREFETCH=1`: the thread that asks the SSD for experts starts before the CPU threads are pinned, so it does not share a core with one of them; `0`: no such thread | after [helton-godoy `3f899655`](https://github.com/helton-godoy/RustingStrata/commit/3f899655) |
| 05 | `STRATA_EXPERT_TIERING=1`: experts that are in RAM are computed while the SSD reads the others; the sums keep their order | ours; idea: [Expert Tiering](https://arxiv.org/abs/2612.15161) |
| 06 | `STRATA_TURING_I8=1`, RTX 20 only: prompts in int8 on the tensor cores; rounds them as on a GTX 16 or RTX 30 | after [st0rer `6cc03181`](https://github.com/st0rer/RustingStrata/commit/6cc03181), written anew |
| 07 | `STRATA_COPRUNE=1` or `CORE,LEAST[,STAY]` (3,0.18,1), **changes answers**: while drafts are checked, weak experts that are not on the card are left out | ours; [LuckySpec](https://arxiv.org/abs/2612.19204), [AcceptMoE](https://arxiv.org/abs/2608.02989) |
| 08 | `STRATA_CACHE_DRAFT=N` (1-8): without `--mtp`, drafts by the experts on the card alone. `STRATA_ROUTE_NEAR=F` (above 1), **changes answers**: experts on the card count F times. `STRATA_SPECFIT=1` now also shortens drafts from the context and stops drafting early | ours; [CCAMoE](https://arxiv.org/abs/2611.28550), [CECAR](https://arxiv.org/abs/2611.20119), [PSR](https://arxiv.org/abs/2610.34721), [EVICT](https://arxiv.org/abs/2605.00342) |
| 09 | `STRATA_KV_BLOCK_CACHE=MIB`: with the window in RAM, the blocks that the search picks stay on the card | after [helton-godoy `4cfd12d8`](https://github.com/helton-godoy/RustingStrata/commit/4cfd12d8), written anew; [PSA](https://arxiv.org/abs/2612.40067) |
| 10 | `STRATA_CARD_KV_GROW=1`: with the window in RAM, two buffers on the card (about 270 MB each at 256K, `--kv q8`) start with room for 32K tokens and grow with the chat; until then experts use the room. One chat, a fixed `--chunk` | ours |
| 11 | `STRATA_SWAP_DEFER=1`: experts change places beside the next token. `STRATA_PLE_WILLNEED=1`: a token's rows of the n-gram table are asked from the SSD at once | after [eiselems `9c9cfa1c`](https://github.com/eiselems/RustingStrata/commit/9c9cfa1c), two of its points |
| 12 \* | `STRATA_ROW_PF=1568`, `STRATA_IQ3_FAST=1`: experts on a CPU without AVX-512 fetch their weights ahead and unpack IQ3 faster, same bits | ideas from Strata (MIT), code ours |
| 13 | always on, a fix: 1.9.1 counted a window in RAM as video memory, so at 256K a 6 GB card got next to no experts | ours |
| 14 \*\* | `STRATA_KV_STEPS=1`: a window in RAM takes its RAM as the chat grows, for every slot of `--parallel` | idea from Strata (MIT), code ours |
| 15 | `STRATA_MTP_WINDOW=32768` \*\*: the draft head keeps the last 32,768 tokens. `STRATA_QSA_F16=1`: the search index in half the video memory, rounds a little differently | the first is an idea from Strata (MIT), code ours |
| 16 \*\* | `STRATA_PF_LEND=1`, `STRATA_PF_PARK_MB=0` with `--chunk dynamic`: a prompt borrows the experts' video memory, so 2,048 instead of 512 tokens are read at once. With it 03 and 10 do nothing: they are the other way, for a fixed `--chunk` | idea from Strata (MIT), code ours |
| 17 | a request with `"latent": true`: the reply also as vectors, and vectors as part of a message (`pool talk`). Compiled, **never run**; `pool talk` tests it on your card before the first use | ours; [CIPHER](https://arxiv.org/abs/2310.06272) |
| 18 | no switch, a fix for 09 with 16: the room of the window cache is taken off before the experts get theirs. Without it the engine did not start on 6 GB with a cache of 85 MB or more (simulated) | ours |
| 19 | `STRATA_QUEUE=1`, with `--parallel`: short messages go first and are read between two pieces of a long prompt; the other chats write as long as they need for a word every 200 ms (another number sets the milliseconds) | ours; the queue rules of [AgentServe](https://arxiv.org/abs/2603.10342), not its division of the card |
| 20 | `STRATA_PF_WAVE=N[,E]` (1: 8192,192), with `--chunk dynamic`: a prompt goes through one layer after the other, so a layer's experts are copied once for N tokens instead of once a piece; other chats write after every layer | ours; [Layered Prefill](https://arxiv.org/abs/2510.08055) |
| 21 | `STRATA_CKPT=1`: points from which a long prompt can be continued, for every chat of `--parallel`; a chat takes over what another one of the same key has read. `STRATA_CKPT_DIR=DIR`: these points on the SSD; `STRATA_CKPT_EVERY=N`: tokens between them (4096) | ours; [FrontierReplay](https://arxiv.org/abs/2611.26020), [HiState](https://arxiv.org/abs/2610.41508) |
| 22 | `STRATA_RIGHT_SIZE=1`, with `--parallel`: finds while running how many chats should share a step; the others take turns | ours; [BigRabbit](https://arxiv.org/abs/2612.22935) |
| 23 | `STRATA_SHORT_CPU=N` (1: 256), **rounds differently**: for messages below N tokens the CPU computes the experts that are not on the card, nothing is copied | ours; [Ostinato](https://arxiv.org/abs/2611.11533) |
| 24 | `STRATA_RUN_AHEAD=1`, with `--parallel`: the chats of a step go through the layers each at its own pace. One whose experts are there runs ahead, chats that are ready at the same layer are computed together, and the SSD is read in the order in which experts are needed | ours; [Bevy](https://arxiv.org/abs/2611.04794). There a missing expert goes to the card, here into the RAM and the CPU computes it |
| 25 | `STRATA_BOARDS=LIBRARY` (`rusting run --boards N`), `STRATA_BOARD_LAYERS=0,1,...`, **changes answers**: FPGA 1768 boards compute whole expert layers in place of the CPU. Only simulated boards so far | ours; the board code is [TritFabric patch 05](../tritfabric/README.md) |
| 26 | no switch: CUDA kernels for Q1_0, the 1-bit type. 1.9.1 loads ISTA-DASLab's DeepSeek V4.1 Flash IQ1_S but had no CUDA kernel for 52 of its 120 expert matrices. Only DeepSeek reaches them ([`rusting run --deepseek`](../../README.md#deepseek-v41-flash-with-rustingstrata)) | ours |
| 27 | `--loop-adapter DIR` (`rusting run --loops 2` or `3`), **changes answers**: every token goes several times through the middle layers, with a trained adapter in between ([Looped-Qwen4](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), MIT). Never run with the real adapter | after [upstream pull request 268](https://github.com/RustingStudio/RustingStrata/pull/268) by rislanov, rebuilt: the adapter's arithmetic is from there, the way it is built in is ours |
| 28 | `--rpc` and `rpc-worker` with DeepSeek V4.1 ([`cluster --deepseek`](../../README.md#deepseek-v41-flash-on-two-pcs)): a second PC computes the first layers. 1.9.1 refuses it. Nothing else changes | ours |
| 29 | `--rpc` and `rpc-worker` with Qwen4: a second PC computes the first layers. 1.9.1 refuses it for models with an n-gram table in their layers; now the main PC sends the table's rows along. One chat at a time. Nothing changes without `--rpc` | ours |

\* `rusting run` sets it on a card of 8 GB or less, \*\* there and with a window of 65,536 tokens or more; `--plain` sets none. All others are off: `rusting run --set NAME=VALUE`
turns one on, `rusting tune` tries them and keeps what is faster. What changes the answers it only reports.

**Checked without a card:** the engine's own tests (699 and 127 passed, with all 27 patches), every kernel compiled for a GTX 16 and an RTX 20 (NVRTC), the kernels of 06 to 09 run on the
CPU (`python3 tests/bantam/rusting_kernels_check.py`), and the whole engine on [a stand-in for the card](../../tests/standin_cuda/run.py): several chats give the
same bits with 02, 12, 14, 15 (without `STRATA_QSA_F16`) and 16, 19, 20, 21 and 24 as without, as long as the same experts are on the card. That says nothing about speed.

Never run on a card. The version is held on purpose: see AGENTS.md, "Engines".

Uses RustingStrata by Vasyl Trefilov.
