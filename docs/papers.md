# Research ideas: papers

Papers the engine could pick up. **✅ = built into an engine here,** all off by default: [the list, with what they gave](#papers-and-their-state). Everything without ✅ is not built. Numbers under "reported" are the authors' own, mostly on large GPUs.
"What if" lines apply their ratio to this project's estimates: that shows the size of the prize, not a forecast. Gains do not add up.

★ = I read passages of the paper, the others only from the abstract. **Output exact** = same text as without the change. Anything else conflicts with the
bit-exact default in [AGENTS.md](../AGENTS.md) and belongs behind a switch. Effort (S days, M weeks, L months) is my guess. Changes to Strata need a patch or an upstream change.

**Two terms.** *Drafting:* a small model or a text lookup guesses the next tokens, the big model checks them all in one pass and keeps the correct ones.
*Recurrent state:* the fixed-size memory of the GDN layers. It cannot simply be rewound, which makes rollback and caching harder.

## 🧭 Questionnaire: which paper fits you?

Tap your answer to open the next question.

**What do you want most?**

<details>
<summary>📥 Faster prompt reading (input tok/s) on a GTX 1660, Strata</summary>
<blockquote>

**What can you do?**

<details>
<summary>Only change settings</summary>
<blockquote>

- **`strata tune --prompt`** tries all of this by itself until it reads 300 tok/s ([how](https://github.com/BenediktChlopik/bun-engine/issues/78)). Never run on a card
- `strata run --set STRATA_BF16_TC=1`: the hyper-connections through fp16 instead of BF16, which this card has no hardware for; answers can differ slightly
- `strata run --prefill 8192` (or 4096): bigger pieces mean fewer passes over the experts ([Tideway](https://arxiv.org/abs/2611.14848)). Needs more video memory, which a 6 GB card may not have; answers can differ very slightly. Not tried here
- `strata run --set STRATA_PROMPT_ATTN_OLD=1`: prompt attention without tensor-core instructions; `strata tune` tries it by itself

</blockquote>
</details>

<details>
<summary>Build Strata myself</summary>
<blockquote>

- **Patch 08** (`strata build`, `strata run --own`): no tensor-core instructions in any prompt kernel, after RustingStrata. On a user's GTX 1660 our build with it read at 134-153 tok/s, the ready-made engine at 133
- **Patch 09**, `STRATA_BF16_F32=1`: the hyper-connections through FP32, the way Strata does it on a GTX 10. Never run on a card
- **Patch 07**, `STRATA_PA_F16=1`: fp16 prompt attention; answers can differ slightly

</blockquote>
</details>

<details>
<summary>Write new code</summary>
<blockquote>

- Category 11 below: stop asking which experts are needed when the piece needs nearly all of them, overlap loading with computing, keep the right experts on the card between pieces

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>⚡ Faster answers</summary>
<blockquote>

**May the output change a little?**

<details>
<summary>No, exact output</summary>
<blockquote>

- **Qwen4 on Strata, ready now:** `strata tune` tries Strata's own draft length by cost (`STRATA_SPEC_COST=1`)
- **Muse, ready now:** [LibraSpec](https://arxiv.org/abs/2608.08721), `muse --fast --draft-alpha 2.2`
- ✅ **Qwen4 on RustingStrata, ready now:** [SpecFit](https://arxiv.org/abs/2610.15417), `rusting run --specfit`; wrote 43 instead of 36 tok/s in one start on an RTX 2060, not kept by the tuner of that day ([single tries](results.md#rtx-2060-tries))
- **Not built yet:** [HybridSpec](https://arxiv.org/abs/2611.04055)

</blockquote>
</details>

<details>
<summary>Yes, with a switch</summary>
<blockquote>

- ✅ [LuckySpec](https://arxiv.org/abs/2612.19204) for Qwen4 on RustingStrata: `rusting run --set STRATA_COPRUNE=1`; wrote 48 instead of 36 tok/s in one start on an RTX 2060 ([single tries](results.md#rtx-2060-tries)); it changes the answers. For Strata not built
- GTX 16 only: fp16 prompt attention, `STRATA_PA_F16=1` (Strata patch 07, no faster on a user's GTX 1660)

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>🟩 I have one RTX 3060 (12 GB) alone</summary>
<blockquote>

**Which model?**

<details>
<summary>Qwen4 on Strata</summary>
<blockquote>

- **Ready now:** `strata tune` (draft length by cost), `strata run --lookup DIR`
- **Prompt reading:** try `strata run -- --prefill 8192`; 12 GB leaves more room for big pieces than a 6 GB card. The [skip-the-expert-question idea](https://github.com/ggml-org/llama.cpp/issues/25859) was reported on an RTX 3060, in llama.cpp; not built in Strata
- **Not measured** on a 3060 with this repository

</blockquote>
</details>

<details>
<summary>Muse</summary>
<blockquote>

- **Ready now:** `muse --fast` (3 bit plus draft model), `--draft-alpha 2.2` ([LibraSpec](https://arxiv.org/abs/2608.08721)), `--lookup DIR` ([how](muse.md#--lookup-drafts-from-files-and-earlier-requests))
- **Long window:** by estimate the 3-bit file fits at 256K if nothing else uses the card ([what fits](muse.md#one-rtx-3060-and-iq3_xxs-what-fits))

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>🛠️ Faster coding and agent work</summary>
<blockquote>

**Which model?**

<details>
<summary>Muse</summary>
<blockquote>

- **Ready now:** [AgSpec](https://arxiv.org/abs/2610.01108)-style lookup, `muse --lookup DIR` ([how](muse.md#--lookup-drafts-from-files-and-earlier-requests))
- **Not built for Muse:** [DraftBridge](https://arxiv.org/abs/2612.23924)

</blockquote>
</details>

<details>
<summary>Qwen4 on Strata</summary>
<blockquote>

- **Opt-in patch:** [lookup drafting](lookup.md), `strata run --lookup DIR`
- **Opt-in patch, no gain in one run on a GTX 1660:** [DraftBridge](https://arxiv.org/abs/2612.23924), `STRATA_DRAFTBRIDGE=1` (`strata tune --own` tries it); on RustingStrata `rusting run --bridge`
- **Not built yet:** [XGrammar-2](https://arxiv.org/abs/2601.04426) for tool calls (constrains output)

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>👥 Long chats and several users</summary>
<blockquote>

**What bothers you?**

<details>
<summary>Reopening an old chat takes long</summary>
<blockquote>

- [HiState](https://arxiv.org/abs/2610.41508), and category 4 below. In RustingStrata as `STRATA_CKPT_DIR` ([patch 21](../patches/rustingstrata/README.md)); slower elsewhere on an RTX 2060

</blockquote>
</details>

<details>
<summary>Several requests at once are slow</summary>
<blockquote>

- Six papers compared for RustingStrata: [which fit](rusting-research.md#several-users-at-once-and-faster-prompts-which-papers-fit). ✅ All six are built (patches 19 to 24)

</blockquote>
</details>

</blockquote>
</details>

<details>
<summary>🔌 More from the FPGA boards</summary>
<blockquote>

- Categories 5 (expert placement; ✅ Bevy and CCAMoE are built) and 8 (boards and links; ideas, none is built) below

</blockquote>
</details>

No answer here has a speed measured on your cards yet.

## What do you want?

| If you want | Look at | It would let you | In Strata today | In RustingStrata today |
|---|---|---|---|---|
| Faster prompt reading on a GTX 1660 | 11 | wait less before the first token | `--prefill`, patches 07 and 08 | int8 prompts, larger pieces that borrow the experts' room |
| Faster answers | 1, 2 | waste less time checking wrong guesses | MTP drafts, `STRATA_SPEC_COST` | MTP drafts, `--specfit` |
| Faster coding and agent work | 3, 9 | reuse text that is already in the chat or repository | `--lookup` (patch 04), DraftBridge (patch 06) | `--bridge` |
| Instant resume of long chats, more users | 4, 6 | keep many more sessions ready in the same RAM | snapshots of long chats (`.tfss`) | chats in RAM, `--shelf GB` on the SSD |
| Less waiting for experts | 5 | hide loading and share the work between users | expert cache in VRAM | expert cache in VRAM, patches 05 and 24 |
| Smaller files, less DDR4 traffic | 7 | fit more experts on a board or read them faster | 3-bit files are the smallest used here | the same files |
| A faster new FPGA core | 8 | use the links and DSP blocks better | not a Strata topic | not its topic |

## Papers and their state

**✅ Built.** All off by default. "No gain" is one user's tuning on an RTX 2060 with swap in use, where the same setting twice differed by 6 to 8 %, so smaller gains could not be seen.

| Paper | Issue | State |
|---|---|---|
| ✅ AgSpec-style lookup drafting | [#7](https://github.com/BenediktChlopik/bun-engine/issues/7) | built: `muse --lookup`, `strata lookup` |
| ✅ LibraSpec | #7 | built for Muse (llama.cpp patch, `--draft-alpha`) |
| ✅ DraftBridge | [#22](https://github.com/BenediktChlopik/bun-engine/issues/22) | in Strata (patch 06; no gain in one run on a GTX 1660) and RustingStrata (patch 01, `rusting run --bridge`), off by default; not for Muse |
| ✅ SpecFit, EVICT | #22 | in RustingStrata (patches 01 and 08, `rusting run --specfit`), off by default; wrote 43 instead of 36 tok/s in one start on an RTX 2060, not kept by the tuner of that day ([single tries](results.md#rtx-2060-tries)) |
| ✅ Expert Tiering, CCAMoE, PSA | none | in RustingStrata ([patches 05, 08, 09](../patches/rustingstrata/README.md)), off by default; no gain on an RTX 2060 ([#45](https://github.com/BenediktChlopik/bun-engine/issues/45)) |
| ✅ CECAR, PSR, AcceptMoE | none | the same (patches 07 and 08); they change the answers, so `rusting tune` only tells what they give |
| ✅ LuckySpec | [#3](https://github.com/BenediktChlopik/bun-engine/issues/3) | in RustingStrata (patch 07, `STRATA_COPRUNE=1`), off by default, wrote 48 instead of 36 tok/s in one start on an RTX 2060 ([single tries](results.md#rtx-2060-tries)); it changes the answers; for Strata measuring tools only, the engine change is open ([plan 4](https://github.com/BenediktChlopik/bun-engine/issues/75)) |
| ✅ AgentServe, Layered Prefill, FrontierReplay, HiState, BigRabbit, Ostinato, Bevy | none | in RustingStrata ([patches 19 to 24](../patches/rustingstrata/README.md)), off by default. On an RTX 2060 Layered Prefill read a long prompt at 531 instead of 416 tok/s in one start and wrote 5 % slower behind it; the checkpoints were slower elsewhere, the others brought no gain ([single tries](results.md#rtx-2060-tries)) |
| ✅ [CIPHER](https://arxiv.org/abs/2310.06272) | none | in RustingStrata (patch 17) for [`pool talk`](pools.md#two-qwen4-talk-with-each-other); never run |
| ✅ [Marconi](https://arxiv.org/abs/2411.19379) | none | the idea, in RustingStrata (patch 37, `rusting run --shelf GB`): [chats stay on the SSD](long-chats.md#chats-on-the-ssd); never run |
| ✅ [Cycle detection for agents](https://arxiv.org/abs/2511.10650) | none | in RustingStrata (patch 43), **on by itself, only reports**: [an agent goes in circles](long-chats.md#agents-in-circles). Word counts instead of embeddings |
| ✅ [jepa.cpp](https://github.com/aselimc/jepa.cpp) (a program, MIT) | none | four of its ideas in our [JEPA prototype](../research_notes/jepa_vla/README.md#what-we-took-from-jepacpp): no convolution, half precision with a check, features in 8 bits, search for actions. The program itself was not run |
| Tried, no advantage: StepJEPA | [#4](https://github.com/BenediktChlopik/bun-engine/issues/4) | prototype only ([#70](https://github.com/BenediktChlopik/bun-engine/issues/70)) |

## Try first (for the 3-bit models)

1. **What is built already**, on the GTX 1660: `strata tune --own` tries DraftBridge and the draft length by cost, and only offers fp16
   prompt attention (its sums differ). One run, no new code; it needs the engine of `strata build`.
2. **LuckySpec on Qwen4 + Strata**, opt-in, ✅ built only for RustingStrata, without a gain on an RTX 2060 ([#75](https://github.com/BenediktChlopik/bun-engine/issues/75)). *What if:* if the paper's gain carried over, the estimated 34-48 tok/s on the GTX 1660 would become about 36-54, at some risk to answer quality.
3. **HybridSpec or LibraSpec for Strata**, only if `STRATA_SPEC_COST` leaves something on the table.
4. ✅ **AgSpec-style lookup drafting:** built as an opt-in patch to Strata ([how](lookup.md)). In a replay without a GPU it saved only 1-6 % of the steps
   on code edits and new files; more only for text that is not in the chat.
5. **Smaller snapshots** (PrefixChain or Tail-Replay). *Gain:* reopen old chats without reading the whole prompt again.

BITCOS helps the ternary model only, so it has moved down the list.

<details>
<summary><b>1. Verify fewer or cheaper draft tokens</b></summary>

Every guess the big model checks can wake up more experts and costs GDN time, even if it is thrown away. These spend that time better.

### [HybridSpec](https://arxiv.org/abs/2611.04055) ★

- **What it does:** Decides per step how many guesses to check. After the first expert router it knows which experts the last guess needs, and drops it if they are too expensive. Also checks the GDN layers for all guesses in parallel.
- **What you get:** Reported 1.30-1.33x over checking every guess, on three GDN + expert models. *What if:* the new core's 82-101 code tok/s becomes about 107-134. Less would carry over if the step length is already well chosen.
- *Output exact · effort M*

### ✅ [SpecFit](https://arxiv.org/abs/2610.15417) ★

- **Here:** built in [RustingStrata](../patches/rustingstrata/README.md), off by default: `rusting run --specfit` (patches 01 and 08). On a user's RTX 2060 it wrote 43 instead of 36 tok/s in one start. Not for Strata.
- **What it does:** Guesses form a tree of alternatives. It picks the branches with the most expected correct tokens per millisecond, so two guesses that share experts are cheaper than two that do not.
- **What you get:** Reported up to 21.6 % faster than the same drafter without it. Lets you check several alternatives without paying for every expert.
- *Output exact · effort M*

### [EcoSpec](https://arxiv.org/abs/2607.12696)

- **What it does:** Prefers guesses that reuse experts already selected.
- **What you get:** Reported up to 1.62x on much larger models. Fewer expert reads per accepted token.
- *Output exact · effort M*

### ✅ [LuckySpec](https://arxiv.org/abs/2612.19204)

- **What it does:** While checking several guesses, skips experts that hardly matter for the result. No training needed.
- **What you get:** Reported +5.9-12.3 % decode on Qwen4-35B-A3B in Strata on a 24 GB L4, your model family and engine. Your cards are smaller, so measure it.
- **Here:** built in [RustingStrata](../patches/rustingstrata/README.md), off by default: `STRATA_COPRUNE=1` (patch 07). On a user's RTX 2060 it wrote 48 instead of 36 tok/s in one start. For Strata only [measuring tools](../research_notes/luckyspec/README.md).
- ***Lossy** · effort S-M*

### ✅ [LibraSpec](https://arxiv.org/abs/2608.08721)

- **What it does:** Uses the drafter's own confidence to choose how many guesses to send. No training.
- **What you get:** Short steps on hard text, long steps on predictable code. The cheapest way to test adaptive length here.
- **Here:** built for Muse, off by default: `muse --fast --draft-alpha 2.2` ([how](muse.md#--draft-alpha-draft-length-by-confidence)). Not for Strata.
- *Output exact · effort S*

### [Sparse-MoE speculation model](https://arxiv.org/abs/2610.38981)

- **What it does:** A formula for how many different experts a group of guesses activates.
- **What you get:** Reported error below 4 %. Makes `estimate_newcore.py` more trustworthy before you spend money on boards. No speed gain by itself.
- *Planning tool · effort S*

</details>

<details>
<summary><b>2. Better drafts</b></summary>

More correct guesses per step mean more tokens per pass over the weights. All of these need a drafter trained for your model, except where noted.

### [LongSpark](https://arxiv.org/abs/2609.37029) ★

- **What it does:** A drafter that reads a small fixed-size summary of the chat, not all of it, so it does not slow down as the chat grows.
- **What you get:** Reported: drafting stays near 3.5 ms from 32K to 128K, while DSpark grows from 6.3 to 13.8 ms. Long chats keep their speed and the drafter needs far less VRAM.
- *Output exact · effort L (training)*

### [D3D](https://arxiv.org/abs/2611.06425)

- **What it does:** The drafter does not wait for the big model's result, so drafting and checking overlap.
- **What you get:** Reported 5.0x over plain decoding where DFlash gets 4.0x (Qwen3-8B). Here: the GPU could guess while the boards check.
- *Output exact · effort L (training)*

### [D-Loop](https://arxiv.org/abs/2610.06011)

- **What it does:** Runs the drafter a second time to repair the end of a guessed block, where mistakes pile up.
- **What you get:** Longer correct runs without a bigger drafter.
- *Output exact · effort L (training)*

### [DraftExpert](https://arxiv.org/abs/2607.24434)

- **What it does:** Trains one tiny extra expert per layer and drafts with the big model itself. Also tells which experts to load next. Already cited in the reports.
- **What you get:** Reported 1.45x decode with experts offloaded. No separate draft model in VRAM.
- *Output exact · effort L (training)*

</details>

<details>
<summary><b>3. Free drafts for code and agents</b></summary>

When a model edits a file, much of the output is a copy of text it has seen. Looking it up costs almost nothing. `speculative.cpp` already does a simple form of this.

### ✅ [AgSpec](https://arxiv.org/abs/2610.01108) ★

- **What it does:** Searches the session and the opened files, not only the current prompt, and learns how long a copy to try.
- **Here:** built, off by default: [docs/lookup.md](lookup.md) for Strata, `muse --lookup DIR` for [Muse](muse.md#--lookup-drafts-from-files-and-earlier-requests). Small gain so far on Strata, because it already looks up the chat itself.
- **What you get:** Reported: a coding benchmark went from 2.72x to 3.61x over plain decoding (Gemma3-27B, 16 parallel requests). Faster file rewrites in coding agents. Expect less for one user and for plain chat.
- *Output exact · effort M*

### [CalTree-LR](https://arxiv.org/abs/2612.31111)

- **What it does:** A tiny model (29 parameters) estimates how likely each looked-up continuation is, and builds a tree instead of one guess.
- **What you get:** A second chance when the most recent match is wrong. Needs tree checking in the engine first.
- *Output exact · effort S-M*

### [Trajectory retrieval](https://arxiv.org/abs/2610.07350)

- **What it does:** Finds near matches in the model's own earlier reasoning.
- **What you get:** Helps long thinking phases, where the model repeats itself with small changes.
- *Output exact · effort S-M*

</details>

<details>
<summary><b>4. Recurrent state: rollback, snapshots, prefix cache</b></summary>

The engine already saves snapshots of long chats (`.tfss`), including about 60 MiB of GDN state each. These make snapshots smaller, or drafting with GDN cheaper.

### [Tail-Replay](https://arxiv.org/abs/2608.30310) ★

- **What it does:** Saves no GDN state. On resume it rebuilds it from only the last 5-10 % of the old prompt.
- **What you get:** Reported 92.8-99.9 % of full quality and up to 14.3x faster first token at 32K. At 32K that means replaying about 1.6-3.3K tokens. You can also reuse any shared opening, not only saved points.
- ***Approximate** · effort M*

### [PrefixChain](https://arxiv.org/abs/2611.40264)

- **What it does:** Stores GDN snapshots as small differences from each other.
- **What you get:** Reported 31-56x smaller. *What if:* 60 MiB becomes about 1-2 MiB, so the cache holds far more chats.
- ***Lossy** · effort M*

### [TreeWY](https://arxiv.org/abs/2608.20961)

- **What it does:** Checks a tree of guesses without keeping a full GDN state for each branch.
- **What you get:** Wider trees in the same memory. The authors report it can cost a few percent when memory is not tight.
- *Method for tree drafting · effort M-L*

### [LumoTree](https://arxiv.org/abs/2609.23900)

- **What it does:** Keeps only the changed parts of the state per branch and replays the accepted path.
- **What you get:** A design to copy for the new core's sequencer, which is not built yet.
- *Method for tree drafting · effort L*

### [CoPI](https://arxiv.org/abs/2612.23679)

- **What it does:** Replays accepted updates in hardware right next to the state memory.
- **What you get:** Reported (simulation only) up to 22.6 % faster checking. A pattern for `nc_gdn_mem.sv`.
- *Hardware idea · effort M*

### [SinkState](https://arxiv.org/abs/2611.14246)

- **What it does:** Keeps the GDN state compressed all the time, not only when saved.
- **What you get:** Reported up to 2.6x less state memory and up to 1.58x decode. More user slots on each board.
- ***Lossy** · effort L*

</details>

<details>
<summary><b>5. Expert placement and offload</b></summary>

The boards and GPUs cannot hold everything. When a needed expert is elsewhere, something waits.

### [H-OPT](https://arxiv.org/abs/2612.35846)

- **What it does:** Drafts further than it checks, only to learn which experts will be needed soon, and keeps or loads those.
- **What you get:** Reported 3.3-17.5 % less time per token. Fewer stalls on cache misses.
- *Output exact · effort M*

### ✅ [Bevy](https://arxiv.org/abs/2611.04794)

- **Here:** built in [RustingStrata](../patches/rustingstrata/README.md), off by default: `STRATA_RUN_AHEAD=1` with `--parallel` (patch 24). No gain on a user's RTX 2060.
- **What it does:** With several users, runs those whose experts are ready and loads for the others meanwhile.
- **What you get:** Reported up to 3.46x llama.cpp throughput. `serve --users 4` would gain total speed, not single-chat speed.
- *Output exact · effort M*

### [Apto](https://arxiv.org/abs/2611.01859)

- **What it does:** CPU and GPU take experts from opposite ends of one queue, so whoever is free does more.
- **What you get:** The split adjusts itself when `dual` or other programs use the CPU. Less hand tuning.
- *Output exact · effort S-M*

### [Mira](https://arxiv.org/abs/2609.38090)

- **What it does:** Predicts the experts of the next layer and sends them early, compressed.
- **What you get:** Reported 5.71x throughput on a memory-starved GPU. Strata already does much of this kind of work, so expect far less.
- *Small quality loss · effort M*

### ✅ [CCAMoE](https://arxiv.org/abs/2611.28550)

- **Here:** built in [RustingStrata](../patches/rustingstrata/README.md), off by default: `STRATA_CACHE_DRAFT=N` (patch 08). No gain on a user's RTX 2060. Not built: loading experts early.
- **What it does:** Drafts with only the experts already in the cache, so no separate draft model is needed.
- **What you get:** Reported up to 2.33x lower latency. Frees draft-model VRAM for more hot experts.
- On an RTX 3080 10 GB with PCIe 3.0: 1.34x. For small cards see [what papers add](rusting-research.md#faster-on-a-gtx-1660-or-rtx-2060-what-papers-add).
- *Output exact · effort L*

</details>

<details>
<summary><b>6. Long context and attention</b></summary>

Every token reads back parts of the conversation memory (the KV cache). It grows with chat length.

### [ReTopK](https://arxiv.org/abs/2607.27692)

- **What it does:** Attention reads only the most relevant entries. Instead of searching the whole history each time, this reuses the last candidates and searches fully now and then.
- **What you get:** Reported 3.07x faster attention at 128K than exact Top-K, at 0.5 % worse perplexity than it. Against full attention, which this engine uses, the paper's table shows clear quality loss at 64K and more, so it is [not built](muse.md#not-taken-over).
- ***Approximate** · effort M-L*

### [KVSeal](https://arxiv.org/abs/2611.40469)

- **What it does:** Compresses the KV cache without losing a bit.
- **What you get:** Reported about 1.3x smaller. *What if:* the 1.4 GiB at 128K becomes about 1.1 GiB. Your Q8 cache may compress differently.
- *Output exact · effort M*

### [JSSA](https://arxiv.org/abs/2610.19026)

- **What it does:** Picks single tokens to read, more finely than block selection.
- **What you get:** Reported up to 6.43x decode at 128K on a B200. A large change for a small machine.
- ***Approximate** · effort L*

</details>

<details>
<summary><b>7. Fewer bytes per weight</b></summary>

Speed here is limited by how fast DDR4 can deliver weights. Fewer bytes mean more speed or more experts per board.

### [BITCOS](https://arxiv.org/abs/2609.16338) ★

- **What it does:** Stores ternary weights as a bitmap of non-zeros plus their signs. Same values, different layout.
- **What you get:** Only helps with many zeros. At 50 % zeros it needs 1.5 bits instead of 1.6, about 6 % less. Reported up to 1.18x on CPU and 1.27x on GPU. **Count first:** below 40 % zeros there is no gain.
- *Output exact · effort S to check*

### [MINE](https://arxiv.org/abs/2611.09424)

- **What it does:** Compresses weights like a zip file and unpacks them while computing.
- **What you get:** Lossless and made for one user at a time, your case. An unpacker in FPGA logic would be new work, and the gain on your files is unknown.
- *Output exact · effort L*

### [LazyWeights](https://arxiv.org/abs/2611.17108)

- **What it does:** Re-tunes quantized weights so they compress well, then Huffman-codes them.
- **What you get:** Fewer bytes to read with fixed-format kernels. Needs re-quantizing the model.
- ***Changes weights** · effort L*

### [Mixture-of-Quants](https://arxiv.org/abs/2612.23031) ★

- **What it does:** Computes each token at 4 bits. If the two best candidates are nearly tied, computes it again at 8 bits.
- **What you get:** Reported: the tie test predicts disagreements well, also on Muse Glimmer 30B, and about 31 % redone tokens recovered 8-bit accuracy. Better answers at close to low-bit speed. Needs both precisions stored.
- ***Near high precision** · effort M-L*

### [ProQuant](https://arxiv.org/abs/2610.30779)

- **What it does:** A better way to squeeze experts to very few bits, done once, offline.
- **What you get:** Better answers from the same file size, with no engine change if the format stays the same.
- ***Changes weights** · effort M*

</details>

<details>
<summary><b>8. Boards, links, FPGA arithmetic</b></summary>

These matter for the unfinished new core.

### [BASIL](https://arxiv.org/abs/2612.19859)

- **What it does:** Sends one stream of weights to several token units on a small FPGA. Already cited in the reports.
- **What you get:** A working design to compare `nc_mvu.sv` against.
- *Output exact · effort M*

### [flash-comm](https://arxiv.org/abs/2611.06634)

- **What it does:** Data carries its own "ready" mark, so no separate wait step is needed.
- **What you get:** A check for `nc_xchg.sv` and the GPU mailbox, which work in a similar way. Possibly lower exchange time.
- *Output exact · effort S*

### [SiFAR](https://arxiv.org/abs/2607.08973)

- **What it does:** Adds up partial results across GPUs without a synchronization step.
- **What you get:** Ideas to cut waiting when boards combine partial sums.
- *Output exact · effort S-M*

### [Cruella](https://arxiv.org/abs/2611.27323)

- **What it does:** One arithmetic unit for two number formats, with two multiplications per DSP block.
- **What you get:** On their board 23 % fewer DSPs than separate units. Yours has about 90 spare, so the idea matters more than the number.
- *Hardware idea · effort M*

### [HeteroLLM](https://arxiv.org/abs/2612.15731)

- **What it does:** A tool that splits a model between GPU and FPGA by itself. Already cited in the reports.
- **What you get:** Test other splits without writing device code for each.
- *Output exact · effort L*

</details>

<details>
<summary><b>9. Agents and tool calls</b></summary>

An agent alternates between writing and waiting for tools.

### [XGrammar-2](https://arxiv.org/abs/2601.04426)

- **What it does:** Forces output to follow the format of a tool call, switching formats on the fly.
- **What you get:** Tool calls that always parse. Characters the format dictates can also be skipped or drafted for free.
- *Constrains output · effort M*

### [Speculative pre-positioning](https://arxiv.org/abs/2606.29565)

- **What it does:** While the session is idle, decodes ahead to the next point where a decision is needed.
- **What you get:** A faster first token on the next turn, paid for with power while idle.
- *Check exactness in the paper · effort M*

### [TomasuLLM](https://arxiv.org/abs/2609.38201)

- **What it does:** Predicts the next tool calls and runs them early in isolated copies.
- **What you get:** Shorter agent runs when builds and tests are slow. It belongs in the agent, not in the engine.
- *Agent side · effort L*

</details>

<details>
<summary><b>10. Most noticed new engine papers (added 2026-12-26)</b></summary>

From a later search for popular papers ([report, in German](../reports/Inference%20engine%20papers%202026.md)). Upvotes are from Hugging Face, stars from GitHub, both
as of 2026-12-26. None of the six reports a measurement on an RTX 3060.

### [SpecPilot](https://arxiv.org/abs/2611.02501) · 242 stars, 20 upvotes

- **What it does:** Agents tune speculative decoding for one deployment. They found tree verification for hybrid recurrent models, batching methods and a lossless 12-bit weight format.
- **What you get:** Reported speedup over plain decoding rises from 4.46x (released system) to 10.87x for one request. Muse Glimmer with DFlash2 is among the setups, on a much larger GPU.
- *Output exact · effort L*

### [ReSink](https://arxiv.org/abs/2612.32186) ★ · 71 upvotes

- **What it does:** Stops hybrid models from looping after old KV entries are dropped while the recurrent state is kept.
- **What you get:** Matters only if the engine drops KV at 256K, which is not checked for Strata. Reported under 0.7 % extra latency.
- *Changes output compared with full KV · effort S*

### [FreeToken](https://arxiv.org/abs/2608.16157) ★ · 18,144 stars, 109 upvotes

- **What it does:** MoE serving on personal machines that shifts experts and work between CPU and GPU to fit the hardware and the workload.
- **What you get:** A yardstick for Strata more than something to copy.
- *Output can depend on where experts run ([IsoMoE](https://arxiv.org/abs/2611.27604)) · effort L*

### ✅ [BigRabbit](https://arxiv.org/abs/2612.22935) ★ · no popularity signal found

- **Here:** built in [RustingStrata](../patches/rustingstrata/README.md), off by default: `STRATA_RIGHT_SIZE=1` with `--parallel` (patch 22). No gain on a user's RTX 2060.
- **What it does:** Keeps changing how many requests run together, because request state and expert cache share the GPU memory.
- **What you get:** Reported up to 1.75x the decode throughput of "Strata" on consumer GPUs. That this is the Strata used here is likely, not confirmed.
- *Exactness not checked · effort M*

### ✅ [HiState](https://arxiv.org/abs/2610.41508) ★ · no upvote count

- **Here:** built in [RustingStrata](../patches/rustingstrata/README.md), off by default: `STRATA_CKPT_DIR=DIR` (patch 21). It was slower elsewhere on a user's RTX 2060.
- **What it does:** Keeps old recurrent checkpoints on SSD and KV entries in fast memory.
- **What you get:** Faster first token when an agent goes back to an earlier context. Reported up to 5.73x on p99 against vLLM-Marconi.
- *Output exact (my assessment) · effort S-M*

### ✅ [DraftBridge](https://arxiv.org/abs/2612.23924) · no popularity signal found

- **What it does:** Uses the first drafted tokens to find matching places in the context and verifies them together with the draft as one tree.
- **What you get:** Reported 1.05-3.83x over the same drafter on code editing, on 8B models. No training, but it needs tree verification.
- **Here:** built for Strata, off by default: `STRATA_DRAFTBRIDGE=1` (patch 06), and in [RustingStrata](../patches/rustingstrata/README.md): `rusting run --bridge` (patch 01). No gain on a user's GTX 1660 (Strata) and RTX 2060 (RustingStrata). Not for Muse.
- *Output exact · effort M*

</details>

<details>
<summary><b>11. Reading prompts faster on a GTX 1660, Strata (added 2026-12-27)</b></summary>

Measured by a user with our setup: [about 137 tok/s](https://github.com/BenediktChlopik/bun-engine/issues/23) reading against 32-34 writing. Which part of
reading is slow on this card (kernels, loading experts, or the CPU) is **not measured**; `strata tune --prompt` shows it, so the right idea gets built. One hint: a file
of half the size (Strata's own formats) read only 8 % faster there (135 against 124 tok/s), so loading experts is probably not the main part.
None of the reports below is for a GTX 16 running Strata.

### [Tideway](https://arxiv.org/abs/2611.14848) ★

- **What it does:** Uses one memory layout while reading and another while answering. Loads the next layer's experts while this one computes, and keeps experts in RAM from one prompt piece to the next.
- **What you get:** Reported 2.40x faster first token on average over the best other system, on a much larger model. Its lead grows with the piece size, from 1.18x at 1K to 1.57x at 8K tokens.
- *Output exact (my assessment) · effort L*

### [Myla](https://arxiv.org/abs/2612.13878) ★

- **What it does:** Made for GTX 10 and RTX 20 era cards. Per layer it decides which missing experts the CPU computes and which are sent to the card, so that both finish together.
- **What you get:** Reported 1.24x (long prompts) and 1.55x (short ones) faster reading than sending every missing expert. Its int8 kernel uses the same `dp4a` instruction as patch 08.
- *Int8 math, compare the answers · effort M-L*

### [Skip the expert question for large pieces](https://github.com/ggml-org/llama.cpp/issues/25859) (a GitHub issue, not a paper)

- **What it does:** A piece of 2048 tokens needs nearly all experts anyway. So do not wait for the list; send whole layers one ahead of the computation. Strata would need its own version.
- **What you get:** Its author reports 1143 to 1880 tok/s with identical tokens, in llama.cpp on an RTX 3060 with PCIe 4.0. Another user in the thread saw no gain from the overlap alone.
- *Output exact · effort M, first check what Strata already does here*

### [MoE-CORE](https://arxiv.org/abs/2610.01950) ★

- **What it does:** Two buffers each hold a whole layer's experts and take turns while the prompt is read.
- **What you get:** No reading figure seen. Needs video memory for two layers of experts, probably too much for 6 GB.
- *Output exact · effort L*

### [DuoServe-MoE](https://arxiv.org/abs/2509.07379) and ✅ [Ostinato](https://arxiv.org/abs/2611.11533)

- **What they do:** DuoServe-MoE fetches experts differently for reading and answering. Ostinato targets the short prompts between an agent's tool calls.
- **What you get:** Only the abstracts were read; no figure taken.
- **Here:** Ostinato is built in [RustingStrata](../patches/rustingstrata/README.md), off by default: `STRATA_SHORT_CPU=N` (patch 23). No gain on a user's RTX 2060. DuoServe-MoE is not built.
- *Effort M-L*

</details>
