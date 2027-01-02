# The patches for RustingStrata

State: 31 December 2026, RustingStrata 1.9.3 by Vasyl Trefilov, 89 patches in [`patches/rustingstrata`](patches/rustingstrata/README.md). They are made for a
GTX 1660 or an RTX 2060 with 6 GB, 16 GB of RAM and a window of 256K. **01 to 24 have run on a user's RTX 2060, with 1.9.1** ([numbers](docs/results.md#rtx-2060-measured)): 36 tok/s writing and 275 reading at 256K; 02, 12, 14 and 16 stayed on, the
others were not kept by the tuner of that day, though 01 (SpecFit), 07 (LuckySpec) and 20 were clearly faster in single tries ([list](docs/results.md#rtx-2060-tries)). **25 to 98 have not run on a real card.** **With 1.9.3 no patch has run on one:**
the port was tested only with a simulated card (64 and 65, ported later, were only compiled with `cargo check`, not tested), the speed is not measured, and every PC needs `rusting build` again. What was checked without a card is [below](#what-was-checked).

- **Set by themselves** on a card below 24 GB: 02, 12, 15 (its first switch), 16, 30 (its first switch), 31 and 49 (its first two switches); with the window in RAM, as on both 6 GB cards, also 14; with `--parallel` between 8 and 24 GB also 33. On every card: 34 and 39; with Qwen4 also 41, which only tells more in the server's statistics, 44, which only works where earlier thinking leaves a chat, and the first switch of 51, which only works where the model does not fit in RAM. On every card also 43, which by itself only reports.
  Always on: 13, 18, 26, 50, 72 (only tells more in `GET /slots`) and the first half of 31.
- **Off until you ask:** 01, 03 to 11, 19 to 24, 32, 40, 53, 54, 56 to 59, 63, 64, 74, 80 to 87, 90, 92 to 94, 96 to 98, 100, 101 and 120 (40 to 79 made for the RTX 3060 first). `rusting tune` tries every one that fits the card and keeps what is faster (80 and 82 only count; what 81 would give it only tells).
- **Only with the draft model DFlash2:** 46, with `rusting run --dflash` ([how](docs/rusting-research.md#rusting-dflash)). `rusting tune` tries it if the file is there.
- **Only for [`pool talk`](docs/pools.md#two-qwen4-talk-with-each-other):** 17. It changes nothing else.
- **Only with FPGA boards:** 25, with `rusting run --boards N` ([how](docs/rustingstrata.md#rusting-boards)).
- **Only when you ask for loops:** 27, with `rusting run --loops 2` or `3` ([how, and what to expect](docs/rustingstrata.md#rusting-loops)).
- **Only with a second PC:** 28 and, for more than two PCs, 61 for DeepSeek ([`cluster --deepseek`](docs/two-pcs.md#deepseek-v41-flash-on-two-pcs)); 29, 35, 36, 38, 48, 66, 70 and 71 for Qwen4 ([`cluster --rusting`](docs/two-pcs.md#qwen4-as-one-model-on-two-pcs)).
- **No patch is there twice.** Some work on the same problem in two ways: [which ones](#do-any-overlap).
- **Not a patch, but set by `rusting run` since 29 December,** so that nothing idles ([what was found](https://github.com/BenediktChlopik/bun-engine/issues/83)): below 24 GB the engine's own `--prefill-cpu` (the CPU computes a part of a prompt's
  experts; off: `--no-prefill-cpu`), and one chat takes every free small card of the PC (one card: `--main N`). Not measured on a card.

```bash
bin/bun-engine rusting build                                      # compiles with all patches; needed again after every update of them
bin/bun-engine rusting run --set STRATA_EXPERT_TIERING=1          # one more switch
bin/bun-engine rusting run --plain                                # without the switches of 02, 12, 14 to 16, 30, 31, 33, 34, 39, 41, 43, 44, 49, 51 and 52
bin/bun-engine rusting tune                                       # tries them all, check: the line "patches :" at the end
```

## What each one does

"Same" in the last column means that the result is the same up to rounding: an expert is rounded a little differently on the card than on the CPU, also in 1.9.3 without patches.

**More experts in the video memory**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 13 | none, always on | with `--parallel` the saved states in RAM were counted as video memory, 66 MB for every chat. 1.9.1 also counted a window in RAM there (at 256K a 6 GB card then held no experts); 1.9.3 does not | same |
| 18 | none, always on | with 09 and 16 together the room for the window cache is taken off before the experts get theirs. Without it the engine did not start on 6 GB with 85 MB or more | same |
| 02 | `STRATA_SAVED_HOST=1`, set | the saved copy of the recurrent state (66 MB) is in RAM | same |
| 15 | `STRATA_MTP_WINDOW=32768`, set | the draft head keeps the last 32,768 tokens instead of the whole window: 40 instead of 272 MB | same |
| 15 | `STRATA_QSA_F16=1` | the search index of the window takes half the room | round differently |
| 03 | `STRATA_LEND_PREFILL=1` | the buffer for reading prompts holds experts while a reply is written. For a fixed `--chunk` | same |
| 10 | `STRATA_CARD_KV_GROW=1` | two buffers as large as the window start with room for 32K tokens and grow. For a fixed `--chunk` | same |

**Reading prompts**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 16 | `STRATA_PF_LEND=1` and `STRATA_PF_PARK_MB=0`, set | a prompt borrows the experts' room, so 2,048 instead of 512 tokens are read at once | same |
| 32 | `STRATA_QSA_TC=1`, **RTX 2060 only** | from token 8,192 on, a prompt searches the window on the tensor cores and reads only the blocks it has chosen. In its author's fork, with other changes, an RTX 2080 SUPER read 262,000 tokens at 2,071 instead of 940 tok/s | round a little differently |
| 06 | `STRATA_TURING_I8=1`, **RTX 2060 only** | prompts as 8-bit integers on the tensor cores. 1.9.3 does that from RTX 30 on, and a GTX 1660 computes the same integers without tensor cores | rounded as on those cards |
| 84 | `STRATA_STAGE_PREDICT=1`, `STRATA_COPY_READY=1` (off, tried by `rusting tune`) | the experts of a layer that are copied before the router has named them are those this prompt used most so far (the first piece: the history), after [ESPA](https://arxiv.org/abs/2612.29160). With `STRATA_COPY_READY` the ones already in RAM are copied first, and on NVIDIA the card waits for each group of 16 as it needs it, not for all of them. Speed not measured | meant to be the same (not checked) |
| 85 | `STRATA_STAGE_EARLY=256` with `STRATA_STAGE_MIN=512` (off, tried by `rusting tune`) | `STRATA_STAGE_EARLY` also for prompts read fewer than 1,024 tokens at a time, which is where it did nothing. Takes card memory for the copies | meant to be the same (not checked) |
| 86 | `STRATA_PF_IDLE=1` | only a measurement: for every layer of a prompt how long the card waits for the host, the CPU for the card and the other way round. It waits for the card after every layer, so the prompt is read more slowly | meant to be the same (not checked) |
| 87 | `STRATA_APTO=1` (off; `rusting tune` only tells what it would give, `tune --lossy` takes it), with `--prefill-cpu` | the CPU and the card take a layer's experts from both ends of one list until they meet, instead of a share fixed beforehand. Not with `--prefill-cpu-frac` set to a fixed share, prompt waves or `STRATA_ZERO_COPY_EXPERTS`. Speed not measured | can differ as with `--prefill-cpu` |
| 93, 94 | `STRATA_PF_STATS=1` | only a measurement: one line per prompt with the tokens read anew and reused, the CPU's time, the host's time for the copies to the card and how long the card's queue waited for them (on NVIDIA; the copies that the two queues order among themselves are not in it) | meant to be the same (not checked) |

What the patches 84 to 87 and 93 and 94 do on a real card was not tried. To measure on the PC with the card, after `rusting build`, with the same long prompt each time:

```bash
bin/bun-engine rusting run --set STRATA_PF_STATS=1                                   # the line per prompt
bin/bun-engine rusting run --set STRATA_PF_IDLE=1                                    # who waits in each layer
bin/bun-engine rusting run --set STRATA_STAGE_PREDICT=1 --set STRATA_PF_STATS=1      # then also with STRATA_COPY_READY=1
bin/bun-engine rusting run --set STRATA_STAGE_EARLY=256 --set STRATA_STAGE_MIN=512 --set STRATA_PF_STATS=1
bin/bun-engine rusting run --prefill-cpu --set STRATA_APTO=1 --set STRATA_PF_IDLE=1  # against the same without STRATA_APTO
bin/bun-engine rusting run --set STRATA_PF_PROF=1                                    # RTX 2060: the parts of a piece, without
bin/bun-engine rusting run --set STRATA_PF_PROF=1 --set STRATA_TURING_I8=1           # and with the IQ3 kernels of patch 06
```

Whether patch 06 computes right on the RTX 2060 needs no card: `python3 tests/checks/rusting_kernels_check.py` compiles its kernels for the CPU and compares the bits with the path of the GTX 16.

**Experts that are not on the card: CPU, RAM, SSD**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 122 | none; x86-64 with AVX2 and FMA, glibc | experts on the CPU work out silu(gate) × up 8 values at a time: that step 2.4 times as fast on a server CPU, a whole reply not measured | same bits |
| 12 | `STRATA_ROW_PF=1568` and `STRATA_IQ3_FAST=1`, set | experts are fetched from RAM ahead and unpacked faster on a CPU without AVX-512: 3.8 → 7.3 GB/s, measured on two cores of an Intel Xeon | same bits |
| 14 | `STRATA_KV_STEPS=1`, set | a window in RAM takes its RAM as the chat grows: 170 MB at first instead of 2,720 | same |
| 04 | `STRATA_CPU_PREFETCH=1` | the thread that asks the SSD for experts does not share a core with a computing one | same |
| 05 | `STRATA_EXPERT_TIERING=1` | experts that are in RAM are computed while the SSD reads the others | same bits |
| 09 | `STRATA_KV_BLOCK_CACHE=85` (MB) | parts of the window that are picked again and again stay on the card | same |
| 11 | `STRATA_SWAP_DEFER=1` | experts change places beside the next token, not before it | same |
| 11 | `STRATA_PLE_WILLNEED=1` | a token's rows of the n-gram table are asked from the SSD together | same |

**Writing on the card**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 30 | `STRATA_HC_FUSE=1`, set | 3 instead of 5 kernel starts before every half layer. 1.9.3 does all of that on AMD cards only, on NVIDIA just the part in the norm | same bits |
| 30 | `STRATA_QSA_PAR=1` | the blocks of the window are picked by the whole card instead of one of its core clusters. Counts in long chats | same bits |
| 53 | `STRATA_ROWS_IQ3=1` (off, tried by `rusting tune`) | a warp reads the weights of 2 to 4 rows of an IQ3_XXS or IQ3_S expert before it decodes the first one, as 1.9.3 does for other types on AMD cards. Speed not measured | the same |
| 54 | `STRATA_MOE_SWIGLU=1` (off, tried by `rusting tune`) | an expert's gate, up, SwiGLU and the rounding to 8 bits in one kernel start instead of two, for IQ2, IQ3 and IQ4_XS experts. After Strata's `STRATA_GU_SWIGLU`. Speed not measured | the same |
| 55 | `STRATA_RPC_PARK=1`, set by `cluster --rusting` | a chat that loses its slot is kept in RAM with `--rpc` too, which RustingStrata 1.9.3 turns off: each PC holds the K/V rows and the state of its own layers, and `--cache-ram` counts all of them together | the same answers on the simulated card; never run on two PCs |
| 56 | `STRATA_ROWS_DENSE=1`, `2` or `4` (off, tried by `rusting tune`) | patch 53 for the weights outside the experts, and for steps with drafts: 2 to 4 rows are read before the first is decoded. 1: 4 rows, 2 with several tokens; 2: never more than 2; 4: always up to 4. After Strata's `Q8_HOIST`, `Q80_ROWS1` and `Q8_V70`. Speed not measured | the same |
| 57 | `STRATA_PF_HC=1` (off, tried by `rusting tune`) | prompts: the streams are written, normed and rounded to 8 bits in one kernel start instead of four. After Strata's `PF_FUSE_COMBINE_WRITE` and `PF_FUSE_INJECT`. Estimate: 1 to 2 % of a prompt's time | the same |
| 58 | `STRATA_HC_BF16=1` (off, tried by `rusting tune`) | patch 30's fused stream read for files whose stream matrices are BF16 (GSQ-RCO); does nothing for UD-IQ3_XXS. Speed not measured | the same |
| 59 | `STRATA_PLE_RAW=1` (off, tried by `rusting tune`) | prompts: the n-gram rows go to the card packed, 1,408 instead of 8,192 bytes a token, and are unpacked there. After Strata's `PLE_COMPACT`. Estimate: 0.1 to 0.3 % of a prompt's time | the same |
| 60 | `STRATA_RPC_HANDOVER=1` (N above 1: from N tokens on), by `cluster --rusting --hand-over` | the engine with `--rpc` loads all layers; a prompt of 2,048 tokens or more is read by it and the workers as a pipeline, then their K/V rows and recurrent state come back, and it writes alone ([how, and what to expect](docs/two-pcs.md#hand-over)) | the same answers on the simulated card; never run on two PCs, no speed measured |
| 62 | with 51 (`STRATA_WARM`), no switch of its own | the quiet warm-up reads the experts in quarters by use, each quarter in the order of the file, so that a hard drive reads on (a warm-up of 8,924 MB took 257 s, #101) | only the order changes; a unit test of it, and `tests/standin_cuda/run.py warm` sees it in the engine's server; no speed measured |
| 63 | `STRATA_QSA_INDEX_FUSE=1` (off, tried by `rusting tune`) | writing: a sparse layer's search is prepared in one launch instead of three. After Strata's `QSA_INDEX_FUSE`. Estimate: 0.1 to 0.3 % | the same |
| 64 | `STRATA_TOOL_CHECK=1` (off; `rusting run --tool-check`) | agents: a tool call names a tool of the request and that tool's parameters. With patch 67 such a request is drafted until `<tool_call>` and again behind the call. Unit test and simulated card (MTP drafts, temperature 0), never run with a real model | only calls change |
| 65 | `STRATA_SHELF_APART=32768` with `--shelf` (off: 16,384) | [the SSD holds more chats](docs/long-chats.md#chats-on-the-ssd): the states kept inside a chat are further apart. A chat changed far back reads up to that many tokens again. About 14 % less room for a 160K chat, calculated | the same bits; `shelf.rs` by itself (with 1.9.1; with 1.9.3 only compiled), never on a real card |
| 68, 69 | `--jlens FILE` (off; `rusting run --jlens`), then `"jlens"` in a request | [a look into the model](docs/rustingstrata.md#rusting-jlens): a reply also gets the likeliest tokens at chosen layers (J-Lens, #120). 68 reads the lens file, 69 copies the states and computes the readout on the CPU; slow, no drafts for that reply. Unit tests, and a tiny random model on the CPU and on a simulated card: same text, same top tokens. Never run with a real model or lens; whether a lens fitted elsewhere reads the same point and stream order is not verified | the same |

**Drafts**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 33 | `STRATA_PARALLEL_DRAFTS=1`, set with `--parallel` between 8 and 24 GB | a chat that writes alone drafts, which 1.9.3 never does with `--parallel`. As soon as a second one writes, they share plain steps. Elsewhere: `--parallel 4 --mtp 1`. The draft layer takes room: simulated 1,412 instead of 1,567 experts stay on a 6 GB card (two chats), 3,968 instead of 4,240 on 12 GB (four chats of 64K) | same |
| 33 | none, always on | after a message of a few tokens the first draft starts from the last word and not from an earlier one | same |
| 01 | `--bridge` | MTP drafts merged with what followed the same words earlier | same |
| 01, 08 | `--specfit` | checks only as many drafts as pay off | same |
| 08 | `STRATA_CACHE_DRAFT=2` | without the draft head: the model drafts with the experts on the card alone. One card only | same |

**Several chats at once, and long prompts** (after six [papers](https://github.com/BenediktChlopik/bun-engine/issues/114))

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 19 | `STRATA_QUEUE=1` | with `--parallel`: short messages first, also between two pieces of a long prompt. The other chats write as long as they need for a word every 200 ms | same |
| 20 | `STRATA_PF_WAVE=1` | with `--chunk dynamic`: a prompt goes through one layer after the other, 8,192 tokens at once, so a layer's experts are copied once instead of once per piece. Also for a single chat | same bits |
| 21 | `STRATA_CKPT=1`, `STRATA_CKPT_DIR=DIR`, `STRATA_CKPT_EVERY=N` | 1.9.3 itself keeps points inside a long prompt (context checkpoints, `--ctx-checkpoints`, 8 a chat). With the first switch a chat also takes over what another one of the same key has read; the others keep up to 32 a chat in files on the SSD and set the tokens between two (both need checkpoints on) | same |
| 22 | `STRATA_RIGHT_SIZE=1` | with `--parallel`: finds while running how many chats should share a step | same |
| 23 | `STRATA_SHORT_CPU=1` | messages below 256 tokens: the CPU computes the experts that are not on the card, none is copied | round differently |
| 24 | `STRATA_RUN_AHEAD=1` | with `--parallel`: chats go through the layers each at its own pace, so nobody waits for another chat's experts | same bits |

**What was read stays read**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 31 | none, always on | a chat put aside with its reply held the window's rows twice in `--cache-ram`; now once, so twice as many tokens fit | same |
| 31 | `STRATA_KEEP_TURNS=1`, set | with `--parallel` the next turn does not read the last reply again (up to now only without `--parallel`). A last message that you change or send again starts where its turn began: two such points a chat, 66 MB each. They are context checkpoints of 1.9.3 (needs `--ctx-checkpoints` above 0) | same bits |
| 34 | `STRATA_KEEP_THINKING=1`, set | an earlier reply goes into the next prompt with the tokens the model wrote, so none of its [thinking](docs/long-chats.md#preserved-thinking) is read again. Without it the engine cuts the text anew and reads the last reply again if one token comes out differently: over the Messages API after nearly every edit of a coding agent, because it sends the arguments of a tool call sorted by name | same words |
| 34 | `--keep-thinking` (`STRATA_KEEP_THINKING=2`) | the same for a program that leaves the thinking out: the model sees it again, as Qwen4's template means it. The window fills faster | the model knows more |
| 37 | `--shelf GB` (`STRATA_SHELF=DIR`, `STRATA_SHELF_GB`) | [what was read stays on the SSD](docs/long-chats.md#chats-on-the-ssd): after a restart, another model in between or too little `--cache-ram` a chat is loaded in place of being read again, and a new chat starts behind a system prompt that any chat had. Inside a long prompt it writes at context checkpoints (needs them on). The engine's own `--prompt-cache` keeps five states and writes each of them whole after every prompt | meant to be the same as if the chat had gone on; **not tried yet** |
| 39 | `STRATA_DROP_GONE=1`, set | [a program that hangs up](docs/long-chats.md#a-program-hangs-up) leaves the queue within half a second, and its prompt is no longer read to the end: the next chat starts behind the piece being read. What was read stays for a second try. 1.9.3 keeps the place and reads the whole prompt for nobody | same |
| 40 | `STRATA_DRAFT_MIN_P=0.5` (`rusting run --draft-min-p 0.5`, with 3 drafts) | Strata's rule for drafts: a further one only while the draft layer was at least that sure of the one before. 1.9.3 drafts more than one only after 11 hits in 12 steps while experts lie on the CPU. In Strata 3 drafts took an RTX 3060 from 61 to 71-86 tok/s with this model ([what else we looked at](docs/rusting-research.md#strata-for-the-3060)). Not for `--parallel`, `--rpc`, `--specfit` or `--bridge` |
| 41 | `STRATA_CPU_STATS=1`, set with Qwen4 | the server's statistics (`GET /api/stats`) tell what the CPU really computed: the seconds for the tokens it wrote (`cpu_secs`) and for prompts with `--prefill-cpu` (`cpu_prefill_secs`). `htop` counts the CPU's waiting for the card as work; [`rusting load`](https://github.com/BenediktChlopik/bun-engine/issues/83) prints the share from these two as "CPU work" | same |
| 42 | `STRATA_DRAFT_SKIP=20-35` (`rusting run --draft-skip 20-35`, with `STRATA_CACHE_DRAFT=2` of patch 08) | the drafts of patch 08 also leave out these layers; the first and the last two always run, and the check runs all ([why not simply stop halfway](docs/rusting-research.md#early-exit-router-reading-ahead-what-works-without-training)). In place of the draft head. Compiled, **never run**; `rusting tune` tries 20-35 and, only if that is the fastest so far, 12-35 and 28-35 |
| 43 | `STRATA_LOOP_GUARD=log`, set; `act`, `redraw`, `note`, `end` by `--loop-guard` | [replies](docs/long-chats.md#replies-that-go-in-circles) and [agents](docs/long-chats.md#agents-in-circles) that go in circles are noticed: text that repeats itself, also nearly, and tool calls that come again with the same arguments and the same or like results. `act` closes the thinking, ends an answer and refuses the call, `redraw` starts looping thinking again with another seed, `note` tells the model, `end` ends the agent's turn. `STRATA_COUNT_TERM=X` (`--count-term X`): a penalty for loops of short lines, which DRY lets through. 1.9.3 has penalties and a thinking budget, but notices no loop. Holds the former patch 45 (`STRATA_CYCLES`); that number is free | `log`: same; the others change only a reply that loops or an agent in a circle |
| 44 | `STRATA_READ_AHEAD=1`, set with Qwen4; `--drop-thinking` | [where earlier thinking leaves a chat](docs/long-chats.md#dropped-thinking) with the user's next message, the rest is read again while nobody waits: right behind the answer, until something is asked, and what was read stays. The state behind the user's message is kept for it as a context checkpoint (needs them on), however many tool calls follow (about 66 MB). Without this the engine reads it all when the message comes, from whatever older state is left | same tokens; pieces can end elsewhere |
| 46 | `STRATA_DFLASH_WINDOW=2048`, set by `rusting run --dflash` | [the draft model DFlash2](docs/rusting-research.md#rusting-dflash) keeps the 2,048 tokens it looks back at, not the whole window: with the window in 8 bits 11 MB instead of 0.7 GB of the card | same |
| 47 | `STRATA_ENDLESS=1` (`rusting run --endless`) | [a chat may outgrow its window](docs/long-chats.md#chats-without-an-end): at three quarters each attention layer keeps the blocks that were picked most, lately above all, down to half a window; the work is done in small pieces behind the tokens and while the card waits. Changes answers from then on: what nothing looked at lately is gone. Qwen4, also on several cards and over `--rpc`: `cluster --rusting PC --endless` (both PCs need the same build). Not with paged K/V (`--kv-stream`) or layers streamed from the SSD |
| 48 | none: takes effect with a picture in the chat | [pictures in `cluster --rusting`](docs/two-pcs.md#pictures-on-two-pcs): the PC with the image reader hands the other one the picture's rows and positions. A chat with a picture writes without drafts and without the guesses of 38 | those of one PC with two cards |
| 49 | `STRATA_SSD_ASK=1`, `STRATA_KEEP_LONG=2048` (both set by `rusting run`); `STRATA_RAM_SET=1`, `STRATA_ADAPT_TOKENS=1` (off, tried by `rusting tune`) | With a model larger than the RAM: the SSD is asked early for the experts that a prompt, the CPU or the reply after it needs, not page by page when they are missing. Titles and summaries leave the RAM before the long chat does. Off: a fixed set of the hottest experts in RAM (a similar one elsewhere read 1.4 to 4 times slower), and expert counts that forget per token instead of per change | the same; the last one can change which experts are on the card |
| 50 | none, always on; `STRATA_QUEUE=1` is set with `--parallel` | [requests are let in while a long prompt is read](docs/quiet-hours.md#quiet-times), so a short message really goes between two of its pieces (patch 19). Without it the engine looks at new connections only between two prompts | same |
| 51 | `STRATA_WARM=1`, set with Qwen4; `STRATA_REST=600`, set by `rusting run --smooth` | [the RAM while nobody asks](docs/quiet-hours.md#quiet-times): the experts that the CPU needs are read into it, the most used ones first, where the model does not fit in RAM; and with `--shelf` the chats leave it for the SSD ten minutes after the last request | same |
| 52 | `STRATA_TRIM_LOOPS=1`, set with Qwen4 | [thinking that went in circles is not shown to the model again](docs/long-chats.md#thinking-that-looped-is-not-shown-again), after clothespin's loop guard v2.1.0. By its author's figures no turn after a loop looped again, against every one before. A trimmed reply is read again once | **others**, where a line of thinking repeats |
| 77 | `STRATA_CHAT_MODES=normal\|endless\|daily` (`rusting run --chat-modes M`, set by the pool for a model whose agents have a [chat mode](docs/long-chats.md#a-chat-mode-for-each-agent)); `STRATA_SHELF_ONLY_DAILY=1` | a request names the mode of its chat in `"chat_mode"`: `normal` ends when the window is full (no squeeze of 47), `endless` is squeezed, `daily` is squeezed and goes to the shelf of 37. `M` is the mode of a request that names none. With the second switch the shelf holds daily chats only. Only tried with the engine's tests on the CPU, never on a card | the model sees less of an endless or daily chat, as with 47 |

**These change the answers.** `rusting tune` tells what they would give and never turns them on:

| Patch | Switch | What changes |
|---|---|---|
| 07 | `STRATA_COPRUNE=1` | weak experts that are not on the card are left out while drafts are checked |
| 08 | `STRATA_ROUTE_NEAR=1.5` | experts on the card are preferred |
| 42 | `STRATA_ROUTE_NEAR=1.5,2` | the same, but the two experts that the router rates highest are taken wherever they lie. The kernel is checked on the CPU, the engine was not run with it |

**With FPGA boards**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 25 | `--boards N` | FPGA 1768 boards compute whole expert layers in place of the CPU; these need no RAM and no SSD while the model writes. If a board fails, the CPU goes on | **can get worse:** 3-bit experts are rounded to the boards' 4-bit format |

**Middle layers in loops**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 27 | `--loops 2`, `--loops 3` | every token goes that often through layers 12 to 27, with a trained adapter in between. Slower, more RAM for the window; thinking may get shorter | **other answers**, by the makers as good as before |

It is RustingStrata's pull request 268 (by rislanov), rebuilt after what the maintainer wrote there on 7 to 20 December:

| In the pull request | Here |
|---|---|
| changes the forward of every Qwen4 run | the engine gets a longer list of layers (56 or 72 instead of 40) that share weights and experts. The code of a layer is untouched; without the option not a single step differs |
| layers 12 to 28, 40 layers, the widths and the model's name are fixed numbers | they come from the adapter's manifest and the model file |
| four adapters by checksum, all version 1.0 | any adapter whose manifest fits; `download loops` takes version 2.2 and checks it |
| one card, one chat, no drafts, no stored chats | MTP drafts, `--parallel`, stored chats, a window in RAM, two cards, FPGA boards |
| two row buffers per token of a prompt | one with two loops |

**What the server tells**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 72 | none, always on | `GET /slots` also has `n_decoded`, the tokens each chat's reply has so far, so the start page has a speed for every chat of `cluster run`. Compiled and the server's tests pass; never run with a model | same |
| 73 | `STRATA_RPC_STAGES=2`, set by hand: `cluster --rusting PC --helper PC2 --stages -- --set STRATA_RPC_STAGES=2` | as `--stages` (66); while every PC has a step or a piece of a prompt, the writing PC first passes the next one on to the last helper and computes then, so that helper is not left waiting ([#129](https://github.com/BenediktChlopik/bun-engine/issues/129)). Also makes patch 71 count that waiting as the helper's | the same bits on the simulated card; there, with two worker processes and kernels that only sleep, 12 to 18 % more tok/s while writing than `--stages` alone. A model of the schedule with made-up times gave -8 to +49 %, nothing with 1 or 2 chats. Never run on real PCs |
| 120 | `STRATA_LOGPROBS=1` | a request with `"logprobs": true` gets the log probability of each token and the likeliest ones (`top_logprobs`, up to 20). Without drafts, so slower. Compiles, never run | the same at temperature 0; other draws above 0 |

**Drafts and the experts they need** ([#141](https://github.com/BenediktChlopik/bun-engine/issues/141), points 4 and 5)

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 80 | `STRATA_DRAFT_MISSES=1` (N above 1: every N checks) | only a count: for the decided token and for each draft of a check, how many experts were not on the card, how many of them no earlier place of that check missed, and how often the draft was right. A line in the log every 256 checks | the same |
| 81 | `STRATA_DRAFT_CUT=0.5` | a draft is not checked where it misses more experts than its chance to be right pays for (the number: the share of a step that goes into missed experts; 0.5 is a first guess). All are checked while little is known and every 16th time. [HybridSpec](https://arxiv.org/abs/2611.04055) asks the same, but looks at each draft before it checks it; here only what each place cost so far is known. Not for `--draft-model` | as with other draft lengths: can differ at a near tie or with sampling |
| 82 | `STRATA_DRAFT_EXPERTS=1` (N: every N checks) | only a measurement: the experts of a draft are guessed from its token (what that token took the last time), and the log says how often the guess was right, beside a guess by the token before. [H-OPT](https://arxiv.org/abs/2612.35846) trains a model for this | the same |
| 83 | `STRATA_DRAFT_PRELOAD=4` (`4,64`: 64 MB a step instead of 32) | the draft head drafts 4 tokens more than are checked, and the drive is asked for the experts guessed for all drafts that are not on the card, so that they are in RAM when the CPU computes them. **Only from the SSD into RAM, nothing is copied to the card**, as H-OPT does. Helps only where the experts do not all fit in RAM; the extra drafts cost a run of the head each | the same |

To measure them on a PC with a card (`rusting build` first; the counts are lines in the server's output):

```bash
bin/bun-engine rusting run --mtp 3 --set STRATA_MTP_ADAPT=0 --set STRATA_DRAFT_MISSES=64 --set STRATA_DRAFT_EXPERTS=64   # what drafts miss, how good the guess is
bin/bun-engine switchbench --only draft-cut,draft-preload                                                               # whether 81 and 83 are faster
```

**Counts in the log** ([#141](https://github.com/BenediktChlopik/bun-engine/issues/141), points 11, 13 and 14), each off unless set

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 96 | `STRATA_VERIFY_TIMES=1` | only a measurement: the time of a check by the number of drafts in it, a line in the log every 128 checks | the same |
| 97 | `STRATA_PLACES_COUNT=1` | only a count: how often the latest earlier place of the text goes on wrong while an older one goes on right; needs `--spec-type` | the same |
| 98 | `STRATA_FORCED_COUNT=1` | only a count: reply tokens that a grammar or the tool check fixed | the same |

All three compile and have unit tests; never run with a model.

**Experts that drafts share** ([#141](https://github.com/BenediktChlopik/bun-engine/issues/141), point 12, first step)

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 100 | `STRATA_DRAFT_SHARED=1` (N above 1: every N checks) | only a count: for every two drafts of a check and every layer, whether they share an expert and how many of the later one's are the earlier one's too, also of those not on the card. No draft is chosen by it ([EcoSpec](https://arxiv.org/abs/2607.12696) would) | the same |

**Text that a format fixes** ([#141](https://github.com/BenediktChlopik/bun-engine/issues/141), point 14, second step)

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 101 | `STRATA_FORCED_DRAFT=1` | a request with a grammar or `response_format` gets no drafts so far. Here the text that the grammar fixes (at most 64 characters) is tokenized and checked in one step; a token that the model would write otherwise is taken back. Only at temperature 0, not with `--parallel` or for the tool check | each token is picked from the logits under the grammar; can differ at a near tie, as with other drafts |

100 and 101 compile (101: also the grammar's unit tests); never run with a model or a card, no speed known.

**Between two models**

| Patch | Switch | What changes |
|---|---|---|
| 17 | a request with `"latent": true` | `pool talk` hands messages from one Qwen4 to the other as vectors instead of text. Compiled, its own tests pass, never run with a model |

**Qwen4 on two PCs**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 29 | the engine's `--rpc HOST:PORT`, and `rpc-worker` on the other PC | a second PC computes the first layers of Qwen4, so each PC holds only its part of the model in RAM and on its card. 1.9.3 refuses this for Qwen4 | the same bits as with the same layers on a second card of one PC |
| 35 | `STRATA_RPC_AHEAD=1`, `STRATA_RPC_EXIT=1` and `STRATA_RPC_HISTORY=1`, set by `rusting run --rpc HOST:PORT` | while a prompt is read, the other PC computes the next piece while this one computes the one before: both cards work at the same time. In 1.9.3 each waits for the other. The first of them also gets the tokens in place of their vectors, so less crosses the network. The server ends when the other PC is lost, instead of failing every later request. And a next turn starts where the history ended and reads only the last reply again; 1.9.3 keeps the reply instead, and reads the whole chat again whenever the next prompt words it differently, as after thoughts | the same bits, with the switches and without |
| 36 | the engine's `--parallel N` with `--rpc`, set by [`cluster --rusting --users N`](docs/two-pcs.md#qwen4-as-one-model-on-two-pcs) | several chats on two PCs, which 1.9.3 refuses. While two or more write, one PC computes the step of one half of the chats and the other PC the other half's, so both cards work all the time. A chat that writes alone goes through one PC after the other, and none drafts | the same bits |
| 38 | `STRATA_RPC_GUESS=auto`, set by `cluster --rusting --users 1` and `rusting run --rpc` with one chat; `1`: always | one chat keeps both PCs busy: while one computes a token, the other computes its layers for the token that the draft head expects next, and takes it back if it was wrong. `auto` measures it against the usual drafts and stays with what is faster | those without drafts |
| 74 | `STRATA_RPC_GUESS_FIRST=1`, set by hand: `cluster --rusting PC --helper PC2 --users 1 -- --set STRATA_RPC_GUESS_FIRST=1` | three PCs or more, one chat: 38 with only the first worker guessing. If the guess is right, the other PCs and the one that writes still compute that token one after the other, so only the first PC's share of a step can be saved. No other PC than the first is asked ahead. `auto` compares with the usual drafts as in 38 | those without drafts |
| 90 | `STRATA_RPC_GUESS_SECOND=1` beside `STRATA_RPC_GUESS_FIRST=1`, set by hand: `cluster --rusting PC --helper PC2 --users 1 -- --set STRATA_RPC_GUESS_FIRST=1 --set STRATA_RPC_GUESS_SECOND=1` | 74, and the second PC computes the guess ahead too: the first PC's rows are handed on while the writing PC computes. A wrong guess is taken back on both. The two compute it one after the other, so this pays only if both together are done before the writing PC. Not with `--endless`; a fourth PC and further ones are not asked ahead. No protocol change | meant to be those without drafts (not run) |
| 92 | `STRATA_RPC_ROUNDS=1`, set by hand: `cluster --rusting PC --users 1 -- --set STRATA_RPC_ROUNDS=1` | one chat, while it drafts: when a round was right throughout, the head drafts two at once, and the first PC computes the second while the writing PC checks the first. Only every other round can go ahead, and the head runs about twice as often for it. The first PC keeps a copy of its recurrent states and rollback snapshots. The first PC needs this build too; the protocol version stays 11, so old and new builds still work together, and without the switch nothing new is sent. A round longer than the reply has room for is taken back. Not with `--endless` | meant to be the same greedy picks (not run); a round that was computed ahead has drafts from one round earlier |
| 66 | `STRATA_RPC_STAGES=1`, set by `cluster --rusting --stages` | three PCs or more: a step of the chats, or a piece of a prompt, goes on to the next PC while the others work on others, so writing gains from 3 chats on. Calculated in #101: 1.6 to 1.7 times | the same bits |
| 70 | `STRATA_KV_STORE=127.0.0.1:PORT`, set by `cluster --rusting --kv-store PC` | a chat that the RAM for parked chats would drop goes to a store on a third PC and comes back when its prompt arrives, in place of being read again. Every PC that computes needs patches 70 and 110 | compiles (`cargo check`); never run, also not on the simulated card |
| 110 | none of its own (`STRATA_KV_STORE` of 70) | puts the store of patch 70 into the engine, which did not include it: nothing went to the store. New messages between the PCs: GIVE, GIVEN, TAKE | compiles (`cargo check`); never run |
| 71 | `STRATA_RPC_TIMES=1`: set by the night shift for its cluster tuning (lines in `runs/pool-tune/rpc-times.log`), else by hand: `cluster --rusting PC -- --set STRATA_RPC_TIMES=1` | only a measurement, for the question why a model over several PCs writes slowly ([#127](https://github.com/BenediktChlopik/bun-engine/issues/127), A2). Every 64 tokens, and when a request ends, the log of the PC that writes says per token: its own time without waiting, and for each worker what it computed, the network, how long its card did nothing; on each PC the time the CPU computed experts, how long programs stood still for a drive (`/proc/pressure/io`, all programs), MB read and pages swapped in. Steps that overlap (38, 36 with 35) are said to be computed partly beside this PC, then the network does not show; with `--stages` (66) the split is not exact. Protocol 11: every PC needs this build. The card's clock is not in it: `nvidia-smi dmon` beside it. Never run over a network | the same; without the switch nothing is counted |

**DeepSeek V4.1 Flash**

| Patch | Switch | What changes | Answers |
|---|---|---|---|
| 26 | none, always on | CUDA kernels for Q1_0, the 1-bit type that ISTA-DASLab's IQ1_S build uses for 52 of its 120 expert matrices ([how to run it](docs/rustingstrata.md#deepseek-v41-flash-with-rustingstrata)). Only DeepSeek reaches them; a Qwen model or draft file with Q1_0 is refused on the card as before | as the CPU computes, up to rounding |
| 28 | `cluster --deepseek [USER@]OTHER_PC` | a second PC computes the first layers ([how to run it](docs/two-pcs.md#deepseek-v41-flash-on-two-pcs)). Only one of them needs the Engram table, and the other can read the model over the network | the same, bit for bit in the tests |
| 61 | `cluster --deepseek PC --helper PC2` | more PCs compute the first layers, one after the other: all together layers 0-19 at most. More memory, no more speed | the same, bit for bit in the tests |

## GTX 1660 and RTX 2060

| | GTX 1660 | RTX 2060 |
|---|---|---|
| 02, 12, 14, 15, 16, 30, 31, 34 set by `rusting run` | yes | yes |
| 06, 32 | do nothing, the card has no tensor cores | tried by `rusting tune` and kept if faster |
| all others | yes | yes |
| chosen by itself with both in the PC | yes | no: `--main N`, the number of `nvidia-smi -L` |

**Both cards in one PC** can run [one model each or one model together](docs/rustingstrata.md#rusting-two-cards). The patches work in both cases, except `STRATA_CACHE_DRAFT`, which is for one card.

## Do any overlap?

| Patches | What they share | Together |
|---|---|---|
| 03 and 16 | both let experts and prompts share video memory | two ways: 03 for a fixed `--chunk`, 16 for `--chunk dynamic`. With `dynamic`, 03 and 10 do nothing. `tune` compares the two |
| 10 and 15 | both shrink the draft head's memory | with both, 15 sets its size and 10 only grows the prompt's buffer |
| 01 and 08 | the switch `STRATA_SPECFIT` | 08 builds on 01: it also shortens drafts from the text and stops drafting early |
| 02 and 13 | both correct what is counted as video memory | different things: the copy of one chat's state, and those of the slots of `--parallel` |
| 04, 05 and 11 | reading from the SSD | different steps: who asks, what is computed meanwhile, the n-gram table |
| 09, 16 and 18 | room on the card | 18 makes 09 and 16 fit together |
| 16 and 20 | what a prompt borrows | 20 needs 16 (`--chunk dynamic`) and borrows about 0.6 GB more while a prompt is read |
| 05 and 24 | experts that come from the SSD | 24 orders the reading by chat and layer itself; 05 then only counts for a single chat |
| 21 and 20 | points in a long prompt | with 20 they lie every 8,192 tokens instead of 4,096 |
| 21 and 31 | points from which a chat goes on | both use the context checkpoints of 1.9.3: 21 starts another chat from them, 31 keeps one where a turn began |
| 31 and 34 | the last reply on the next turn | 31 keeps its state, 34 makes the next prompt fit it |
| 37 and 21, 31 | states from which a chat goes on | the longest one counts; 37 is only asked for what the RAM does not have |
| 37 and 34 | replies after a restart | 37 keeps the replies' own tokens too, for 34 |
| 39 and 37 | a prompt that ends early | 39 keeps what was read in RAM; with 37 it goes to the SSD too, once 4,096 tokens are new |
| 31, 33 and 35, 36 | a second PC | with `--rpc` a reply's state is not kept (the other PC has room for one state, and that is the history's) and no chat drafts beside others: `rusting run --rpc` sets neither switch |
| 24 and 33 | several chats that write | 33 only counts while one chat writes, 24 from two on |
| 32 and `STRATA_CUDA_QSA_GATHER=N` | reading only the chosen blocks | the second is the engine's own switch and says from which token on; with 32 it is 8,192 unless you set it |
| 27 and 20, 24 | the order in which layers run | with loops 20 and 24 do nothing |
| 06 and `STRATA_GEMM_FMA=1` | integers for prompts on an RTX 2060 | either one; the second is the engine's own switch |

A second patch for the RTX 2060's integers was left out, because 06 does the same.

## What was checked

**80 to 83** (on 1.9.3): their unit tests, and [the simulated card](tests/standin_cuda/run.py) (`run.py experts`). There every expert is in RAM, so 83 never read from a drive, and its tiny model says nothing about how good the guess is. Never run on a card or a real model; no speed is known.

**122** (on 1.9.3): all 2³² f32 gates give the same bits as one by one (glibc 2.39), and `cargo check`. Not run on the simulated card or with a model.

**All of this was done with RustingStrata 1.9.1, before the patches were ported to 1.9.3.** The port was tested only with a simulated card; 64 and 65 were only compiled (`cargo check`), not tested.

On 28 December every patch was read line by line and run on [a stand-in for the card](tests/standin_cuda/run.py): it runs the engine's CUDA code on the CPU with a tiny model.
After every step all experts on the "card" were compared with the model file, and every token of a reply was computed again by itself.

| On the simulated card | Patches switched on | Wrong experts | Wrong tokens |
|---|---|---:|---:|
| GTX 1660, no switches | 13, 18 | 0 | 0 |
| GTX 1660, as `rusting run` starts it on 6 GB | 02, 12, 14, 15, 16, with 11 | 0 | 0 |
| GTX 1660, one buffer for prompts and experts | 03; 03 and 11; 03 and 10 while the window outgrows its buffer, also with 14 and 15 | 0 | 0 |
| GTX 1660, drafts | 01 (DraftBridge); 01 and 08 (SpecFit); 08 (`STRATA_CACHE_DRAFT`) | 0 | 0 |
| RTX 2060 | 06; 06 with what `rusting run` sets and 04, 05, 09, 11 | 0 | 0 |
| both cards, one model | none; 03; 03 and 10; 09; what `rusting run` sets; 02, 03, 05, 06, 09, 10 and 11 together | 0 | 0 |

A wrong token is one that the model, asked again without any shortcut, would not have chosen.

- **The engine's own tests** pass with all 34 patches: 694 and 128, without 12 that need NVIDIA's compiler or a card, and the 5 with a synthetic DeepSeek model.
- **Several chats** in turn, also two at once with `--parallel 2`, give the same bits with 02, 12, 14, 15 and 16 as without them, as long as the same experts are on the card.
- **NVIDIA's own compiler** (NVRTC 12.8) takes the kernels for both cards, with and without 06, 09 and the search index of 15, and that of 27.
- **Memory at 256K** on 6 GB, simulated with the real model's shapes and expert sizes: 1,706 of 10,496 experts on one card, 5,618 on both cards together.
- **25 with simulated boards:** the results of a layer are 4 % off the CPU's (13 % with IQ4_XS) on random weights; after a failure of the board they are the CPU's, bit for bit.
  The whole engine also ran with a simulated card and a board that held 2 of 8 layers: it answered and went on with its chats, some words differed.
- **27 with drawn adapters** ([`loops.py`](tests/standin_cuda/loops.py)) on the simulated card. One whose gates are closed must give exactly what the model gives without loops, and it does, bit for bit: with two and with three
  loops, and with two loops also with what `rusting run` sets on 6 GB plus drafts and patch 09, with two chats at once, with one model on both cards (the same layers on each), and with a
  simulated FPGA board that computes a looped layer. With open gates the card's arithmetic agrees with a plain
  reference on the CPU, written from the same formulas: below 0.002 % for the adapter alone, within 0.01 at values of about 2 for the whole small model. The plan of the real model's memory fits 6 GB at 256K with two
  and three loops. What was not possible here: the real adapter, so nothing is known about its answers with this engine.
- **07 changes the answers, as it says:** no wrong experts, one other token in three replies.
- **Only read, or tested by parts:** `STRATA_ROUTE_NEAR` of 08 and 17. What 04, 05 and `STRATA_PLE_WILLNEED` save on a real SSD, the tiny model cannot show.

- **19, 20, 21, 23 and 24** were checked with [`session_check`](tests/standin_cuda/run.py) on the simulated GTX 1660, half of the experts not on the card: four chats at once with 24 (also with an SSD imitated as very slow, where
  chats really ran ahead of each other), prompts with 20 (also with MTP drafts), a short message inside a long prompt with 19, and a chat that takes over another one's start with 21 give the same bits as without. With 23 the last digits differ.
  The engine's server with five requests at the same time gave the same answers without a switch, with 19, and with 19, 21, 22 and 24 together ([`run.py users`](tests/standin_cuda/run.py)): the short message was answered
  before the long prompt instead of after it, and the second question about the long text read 120 of 568 tokens new. At 256K on 6 GB the plan holds with 20: 995 instead of 1,384 experts stay on the card while a prompt is read.

- **Pictures with our patches** ([how to use them](docs/rustingstrata.md#rusting-vision); no patch of ours is needed) were checked with [`picture_check`](tests/standin_cuda/picture_check.rs) on the simulated GTX 1660, the window in RAM in 4 bits and half
  of the experts not on the card: one picture, the same again, the next turn, another picture of the same size, two pictures behind more text, then text alone. Every result has the same bits with 02, 12, 14, 30 and
  31 as without. Against the model computed on the CPU the scores differ by at most 0.8 % of their range, also with a draft head and its half window (15), with prompts that borrow the experts' room (16) and with two chats. A picture read beside a chat that writes changes
  neither. The engine's server, with 34 as well, took PNG files, read them with a tiny made-up image reader on the simulated card, and gave the same seven answers as without a card. Not checked: the real reader, a full card (the engine then goes on with the CPU, by its code), 19 to 24, 27, 32.
- **30 to 33** were checked on the simulated cards too:
  - **30:** five chats in turn and three at once give the same bits with both switches as without, also with half of the experts not on the card, and with the layers run twice (27).
  - **31:** the turn behind a kept reply gives the same bits as if the chat had simply gone on, with one chat and with three; a changed last message starts where its turn began.
  - **32:** of 65,536 blocks it picks the same 512 as a plain sort, and its scores and its attention differ from plain ones by less than 0.000001. NVIDIA's compiler takes the kernels, with the window in 8 and in 4 bits.
    In the whole tiny model, behind 330 tokens, the score of the best word moved by 0.3 % (by 0.04 % between the engine's own two ways), and one word of four became another one: it computes in half precision, as an RTX 20 does with the rest of a prompt anyway.
  - **33:** with a tiny model whose drafts are often right, 28 of 74 were taken and every word was the one of plain steps: alone, after steps shared with another chat, beside a prompt that is being read (also layer by layer, 20) and in the next turn.
    The server gave the same nine answers with and without drafts, 53 of 116 taken.

- **34:** three turns of a chat with thinking on the server with the tiny model ([`run.py turns`](tests/standin_cuda/run.py)). For a program that sends the thinking back, the second turn read 50 of 188 tokens: only the new message and the marks
  around it. Without the patch it read 90, because it read the whole short reply again. Over the Messages API: 49 instead of 89. For a program that leaves the thinking out, with `--keep-thinking`: 50 instead of 72. With `--parallel 4` the same numbers. A tool call with its arguments out of order was tried with the server's own functions and Qwen4's template, over both APIs.

- **39:** the server with the tiny model ([`run.py gone`](tests/standin_cuda/run.py)): one program hangs up while its prompt of 349 tokens is being read, another one while it waits. The waiting one was out of the queue after half a second (without the
  switch it was still there when the next chat was answered), the reading stopped after 222 tokens, and the second try read the other 127. All answers are the ones of a server where nobody hangs up, drawn with a fixed seed: with one chat, with what
  `rusting run` sets on 6 GB, with that and the shelf of 37, and with four chats and 19, 20, 21 and 33. A connection cut by the firewall was noticed after 121 seconds, also behind the pool's address.
  All 724 library tests and the server's 128 pass with all 39 patches, that of 37 (`the_shelf_gives_a_chat_back`) among them.

- **44:** the tiny model on the simulated card. The scores ([`ahead_check.rs`](tests/standin_cuda/ahead_check.rs)): a prompt whose start was read ahead has bit for bit the scores of the same prompt read in the same pieces in a chat that never
  had thinking, also when another chat took the slot in between. Against the prompt read in one go they differ by at most 0.02 of 2.2 (0.03 when the reading ahead was ended once), and so do two plain readings whose pieces end in other places.
  A wrong guess, where the thinking is still there: read again from the user's message, no difference to a fresh chat. The server ([`run.py ahead`](tests/standin_cuda/run.py)), a turn with three tool results: the next message
  read 40 of 420 tokens instead of 314, and 40 of 412 instead of 316 with another chat in between; behind a program that leaves the thinking out 275 instead of 314 the first time, when that is not known yet, and 37 instead of 65
  from then on. A message that comes in the middle ended the reading behind the piece, and 203 of 376 tokens stayed. The same with `--parallel 2`, only with the other chat in between. 24 unit tests (the text that is guessed, the queue, the kept replies, the loop guard) pass. Not run: a real card, the real model, and the engine's other tests with 44 patches.

- **43, the agent's calls** (as patch 45, before the two became one): 10 unit tests for the rule itself (circles of one and several calls, other arguments, other results, tables with new numbers, long chats). Then the server with a tiny model on a simulated card and an agent that calls
  the same tool four times ([`run.py cycles`](tests/standin_cuda/run.py)): switched off and on report the replies are the same, and every turn reads 134 new tokens. With the note it reads 352 in every turn: the note itself, nothing
  twice. With `end` the server closed the fourth round, and the reply is complete in all four forms (OpenAI and Messages API, whole and streamed). Not run: a real agent. How often it is wrong is not known.
- **46:** the rows of the draft model's window over 16,000 made-up steps with long prompts and chats that go back (unit test). Then the server with tiny models on a simulated card and a window of 64 tokens
  ([`run.py drafts`](tests/standin_cuda/run.py), two turns, about 300 tokens): the replies are the same without drafts, with the whole window and with 64 positions, and all 90 drafts are the same with the short window as with the
  whole one. The tiny draft model guesses nothing right, so accepted drafts were not seen. Memory at 256K on a simulated GTX 1660, with the real shapes: 1,200 instead of 698 experts on the card. Replies and drafts were compared with all patches but 44. Not run: the real draft model, a real card.
- **52:** 4,000 random chats of repeating lines in several scripts give the same prompt, letter by letter, as the template file it comes from, and chats without repeats the same as without the switch. Two unit tests. Not run: the real
  model, so whether it loops less in 3 bits is not known, nor how often a healthy chat has to read a reply again.
- **49:** 122 of the engine's own tests in the four changed parts were called, 120 pass, 2 want a card; three are new (which experts stay in RAM, which chat leaves first, how fast the counts forget). Then the server with a
  tiny model on a simulated card that holds 96 of 256 experts, told that the model does not fit the RAM (`STRATA_PRELOAD=0`), one chat of two turns ([`run.py users`](tests/standin_cuda/run.py), `ONLY=alone`): the replies are the
  same without the switches, with `STRATA_SSD_ASK`, `STRATA_KEEP_LONG` and a RAM set of 20 MB (57 to 61 of 160 experts), and with `STRATA_ADAPT_TOKENS` beside them. This model repeats itself, so that says little about small
  differences. Not run: a real SSD that is too slow, a RAM that is too small, a real card. **No gain is known, only the reason for one**
- **41:** the server with the tiny model on a simulated card of 650 MB, which holds a part of the experts. The build with all 41 patches: with the switch the statistics have both figures; without it they have
  neither, and the record is the one of 1.9.1. Measured in the build before, with 01 to 39 and this patch: one request of 497 prompt tokens and 24 written ones, with `--prefill-cpu`: `cpu_prefill_secs` went from 0.42 to 0.79
  and `cpu_secs` from 0.03 to 0.16; without `--prefill-cpu` `cpu_prefill_secs` stayed at 0 and `cpu_secs` went from 0.03 to 0.19. `rusting load` was tried with a stand-in server that tells these figures and with one that
  does not ([`load_check.py`](tests/checks/load_check.py)). Not run: a real card, and the engine's own tests with 41 patches. The patch adds up times that the engine measures anyway and computes nothing else.

- **47:** the tiny model on a simulated card, a window of 768 tokens in 4 bits in RAM. One PC: which blocks stay, that each is there once and that K, V and search keys belong together, a chat put aside and taken back (the same bits), a prompt of two windows
  (`a_chat_outgrows_its_window`). With half of the layers on a worker: the same bits as two cards in one PC for a prompt longer than the window, the next turn, drafts, and two chats that share steps; and a squeeze beside a guess, with the work done while a machine waits (`qwen4_rpc_endless`).
  The server as a cluster of two processes ([`run.py long`](tests/standin_cuda/run.py), CLUSTER=1): a chat of 1,059 tokens in a window of 768, four squeezes beside it, each turn read only what was new, then another chat.
  Never with the real model, so neither the time nor the answers after a squeeze are known.
- **48:** the same model with drawn rows as pictures, layers on a worker against two cards in one PC: one and two pictures, the next turn, a picture beside a chat that writes (`qwen4_rpc_pictures`). Never with the real image reader over a network.
- **38:** a chat with the first layers on a worker, with the settings of `rusting run --rpc` on 6 GB: right and wrong guesses (prescribed ones), a state saved while a guess is with the worker, the next turn, changes between guesses and drafts:
  the bits of plain steps (`qwen4_rpc_guess` in the engine's `tests/rpc.rs`). The tests of 35 and 36 for the history and for several chats and 614 library tests pass with it. Not run again: the long comparison of 29 and 35, and the server with a second process.
- **74:** the same chat as for 38 with two workers, a third of the layers each, against three cards in one PC: right and wrong guesses, a state saved while a guess is with the first worker, the next turn, changes between guesses and drafts: the same bits
  (`qwen4_rpc_guess_three`); without the switch nothing is guessed there. One process, prescribed guesses. Never run as a server on three processes, on real PCs or with the real model; no speed is measured.
- **90:** compiles, not run. A test is there (`qwen4_rpc_guess_both`: the chat of 74 with both workers guessing, against three cards in one PC) but never passed. Not tried either: a lost connection or a timeout while the rows are handed on, and beside patch 71's measuring.
  Never run as a server on three processes, on real PCs or with the real model; no speed is measured.
- **92:** compiles, not run. A test is there (`qwen4_rpc_rounds`: prescribed drafts, with the switch and without) but never passed. Not tried either: a worker of an older build, beside `STRATA_DRAFT_CUT`, sampled answers, the server, two workers, real PCs, the real model.
  No speed is measured, and it can be slower: the extra drafting is paid on the writing PC.
- **37:** the files by themselves: a chat that goes on after a restart, at every kind of length, from a shorter state in RAM, with a changed message, behind a shared system prompt; the limit of the folder; damaged, cut and missing files; a disk that takes no more;
  the replies' tokens after a restart (17 tests of `src/shelf.rs` and `src/replies.rs`, run outside the engine). **What puts them into the engine compiles and has not been run:** neither its test (`cargo test the_shelf_gives_a_chat_back`), nor
  [`run.py restart`](tests/standin_cuda/run.py), nor a card. A full `rusting tune` now runs it on the user's card at its end: a prompt of 16,000 tokens, a restart, the same prompt again, in a
  folder of its own, and it says both times.

- **26:** a small synthetic DeepSeek model with Q1_0 experts gives the CPU reference's values within 1.4 % on the simulated RTX 2060, RTX 3060 and GTX 1660 SUPER, and the engine's log shows that the new kernels ran. NVRTC 12.9 takes the
  kernels for sm_75 and sm_86. The real model (214 GB) was never loaded; an Engram table in a file of its own was tried with the tiny model only. The engine's library tests pass with all 26 patches (685; one more needs a real card), and several chats run on the simulated GTX 1660.

- **28:** a synthetic DeepSeek model of five layers on two processes, the first one without the Engram table, gives the logits of one process bit for bit: prompts in pieces, single tokens and a second
  conversation, cut at two places, on the CPU and on the simulated GTX 1660. The start command was tried with stand-ins for `ssh`, `sshfs` and the engine ([`rusting_cluster_check.py`](tests/checks/rusting_cluster_check.py)).
  593 of the engine's library tests pass with all 28 patches; those that compile kernels were not repeated, the patch changes none. Two real PCs, a real network and the real model were never tried.
- **61:** the same synthetic DeepSeek model on three processes (two workers, one after the other) gives the logits of one process bit for bit, on the CPU and on the
  simulated GTX 1660 SUPER. Three real PCs, a real network and the real model were never tried.

- **29:** the tiny Qwen4 on the simulated GTX 1660, its first layers on a worker ([`run.py test`](tests/standin_cuda/run.py) with the engine's `tests/rpc.rs`): every logit of prompts in several pieces, of chats that go on
  and of drafts that are checked and taken back has the same bits as with the same layers on a second card of one PC, with half of the layers on the worker and with two of eight. Two real PCs and the real model were never tried.
- **66:** two chats and more on the tiny Qwen4 with two workers, stages off and on: the same words and the same logits as three cards in one PC, for steps and for pieces of a prompt (`qwen4_rpc_three_stages`), and the engine's server with two worker processes gives the answers of one PC with three cards. Real PCs, a real network and the real model were never tried.
- **35:** the same test with the worker one piece of the prompt ahead (`STRATA_RPC_AHEAD=1`) and without: the same bits as two cards in one PC, with drafts, with only the first two layers on the
  worker (the layer of the n-gram table among them), with two cards on the main PC, with a reply that is kept for the next turn, and after a prompt that was given up halfway. It ran with the
  settings of `rusting run --rpc` on a 6 GB card: the window in RAM in 4 bits and the switches of 02, 12, 14, 30 and 31. A lost worker is told from a refused step by its type (the engine's unit tests).
  With `STRATA_RPC_HISTORY=1` a next turn starts where the history ended and has the bits of one PC that keeps no reply; without it the reply is kept on the worker too.
  **That both PCs then compute at the same time is the order in which the code hands the pieces over; the time it saves was not measured.**
- **36:** three chats with the first layers on a worker, with the same settings: prompts, steps that share a forward, a kept reply, a long prompt in one slot while the others write, a slot that starts
  over. The same bits as two cards in one PC, with the steps one after the other and with the worker a step ahead; a step that fails halfway leaves its slot empty on both machines and the others go on.
  The server with a second process as the other PC ([`run.py cluster`](tests/standin_cuda/run.py)) gave seven chats, some at the same time, the answers that it gives with two cards in one PC.
  598 of the engine's library tests pass with all 36 patches (those of the three card backends were not repeated; 35 and 36 change none of them).

**Two faults were found and repaired:**

| Where | What happened | Who was affected |
|---|---|---|
| 03, together with 10 | when the window outgrew a buffer and experts had to give way, the next prompt was computed in a buffer that still held experts. The model then only answered with one meaningless token (reproduced on the stand-in) | only with both switches on, as `rusting tune` tries them |
| 13 | with `--parallel` 1.9.1 also counts the saved states in RAM as video memory, 66 MB for every chat | `--parallel` on cards above 8 GB or with `--plain` |

What the stand-in cannot show: speed, faults of a real driver, and two things that really happen at the same time on a card. `rusting check` compares the answers on the real card.

## Tuning

`rusting tune` starts the model with one setting after the other: every patch, and every setting of the engine that can matter on the card, about 100 tries, 17 with `--quick`. Every try loads the model again, so plan a night. At the end it runs 2, 4 and 8 chats at once for 19, 21, 22 and 24 and writes `start-tuned-users.sh` for `start rusting --users N`.

- **Progress is saved** after each try in `runs/rusting/tune-state.json`. Stop with Ctrl-C; the same command goes on. `--fresh` starts over.
- **A finished `--quick` counts for the full run:** its results are not measured again.
- After `rusting build`, with another model file or other options it starts over, because old results would not be comparable.
- At the end `patches :` says what became of each patch: turned on, turned off, stays on, faster but your choice, no gain, failed, not tried here.

## Where they come from

Code or ideas of [helton-godoy](https://github.com/helton-godoy/RustingStrata) (04, 09), [eiselems](https://github.com/eiselems/RustingStrata) (03, 11) and
[st0rer](https://github.com/st0rer/RustingStrata) (06), [Marco Martini](https://github.com/marcomartini97/RustingStrata) (32) and [initialed85](https://github.com/initialed85/RustingStrata) (33), kernels of RustingStrata for AMD (30), ideas of [Strata](https://github.com/Niko1221/Strata) (MIT: 12, 14, 15, 16) and of papers (01, 05, 07, 08, 09, 19 to 24). The commits and papers are named in
each patch file and in [the table there](patches/rustingstrata/README.md); what their authors measured is in [the research](https://github.com/BenediktChlopik/bun-engine/issues/115).
All patches are under the RustingStrata License 1.0 (`patches/rustingstrata/LICENSE-RustingStrata`).

Uses RustingStrata by Vasyl Trefilov.
