# Idle-time prefill of the next prompt, and placing recurrent-state checkpoints

Date: 29 December 2026. How each source was read is marked: **[body]** = full-text passages, **[page]** = page read through a fetch tool that answers questions about it (not word for word), **[abstract]** = abstract only, **[local]** = file on this machine. "Own calculation" and "Inference" are ours. All speeds of others are data-centre or phone hardware unless stated.

## Which papers and engines prefill or compact in idle time?

### Takeaway
One paper describes almost exactly our idea (Speculative Pre-Positioning, June 2026): read the predictable part of the next request in the idle window, at lowest priority, and throw it away if the history changes. We found no paper or engine that does it for the "thinking is removed at the next user message" case. Most agent-serving work *keeps or reloads* old state during idle time and does not compute new state.

### Cited Findings
- **Speculative Pre-Positioning** (LayerScale, arXiv 28 June 2026) [body]. Reads the session forward to its next "decision point" (header of the next query, or the envelope after a tool call) between requests, with the target model itself. The next request then pays one state restore plus only its own new tokens. — [arXiv 2606.29565](https://arxiv.org/html/2606.29565)
  - The work costs no waiting time only if it fits the idle window; even a request that misses the shortcut still profits from the part already read. — [same](https://arxiv.org/html/2606.29565)
  - Measured: first token P50/P99 53.1/66.9 ms cold against 1.01/1.35 ms on the fast path. The 1 ms comes from serving one *cached token* and is irrelevant for us; the entries were short (0.843 ms per prefill token). — [same](https://arxiv.org/html/2606.29565)
  - Caveat: single author, company paper, short entries, part of the figures derived from a model and not measured.
- **Raincheck** (29 Oct 2026) [abstract]. Leaves part of a long multimodal input unread, answers, and continues the unfinished prefill afterwards in free scheduling gaps. Covers hybrid recurrent models (Qwen3.5-9B). Mean first-turn TTFT up to 24.1% lower, under 0.5% more time per output token. Closest precedent for "the read goes on after the answer". — [arXiv 2610.39562](https://arxiv.org/abs/2610.39562)
- **OmniCast** (22 June 2026) [abstract]. Loads KV likely needed next *while the user speaks*. It reloads, it does not recompute. P90 time to first audio 1.55x lower on average. — [arXiv 2606.22983](https://arxiv.org/abs/2606.22983)
- **Answering While You Type** (19 Oct 2026) [abstract]. Starts *generating* from an incomplete request and revises it; the abstract has no numbers. — [arXiv 2610.26296](https://arxiv.org/abs/2610.26296)
- **Continuum** (arXiv 2511.02230) [abstract]. After a tool call it pins the KV in GPU memory for a time-to-live derived from reload cost and queueing delay. Keeps, does not compute. Claims over 8x better average job completion time. — [arXiv 2511.02230](https://arxiv.org/abs/2511.02230)
- **Adaptive KV Retention at human-approval timescales** (31 Aug 2026) [abstract]. For waits of minutes to hours: dropping the KV makes resuming nearly 10x slower; its controller beats Continuum's active goodput by 41-52%. — [arXiv 2608.30830](https://arxiv.org/abs/2608.30830)
- **CARTA** (9 Dec 2026) [abstract]. *Plans* compaction for idle sessions (which old tool results to mask), weighing tokens saved against recovery cost. The abstract does not say that the compacted context is read ahead of time. — [arXiv 2612.14381](https://arxiv.org/abs/2612.14381)
- **CachedAttention** (USENIX ATC 2024) exists; it keeps KV of multi-turn chats across memory tiers and, according to PORTAL's related work, also supports context truncation. — [arXiv 2403.19708](https://arxiv.org/abs/2403.19708), [arXiv 2612.19499](https://arxiv.org/html/2612.19499)
- **Pensieve** exists (Yu and Li, arXiv 2312.05516), confirmed from a reference list only. — [Marconi's references](https://arxiv.org/html/2411.19379v3)
- **How long is the idle window?** TraceLab, coding agents [page]: a human wait has mean 46.7 min, **median 1.4 min**, P90 20.6 min. A tool runs mean 18.4 s, **median 0.3 s**, P90 13.6 s. The paper names prefetching and keep-alive for idle time, but not prefill or compaction. — [arXiv 2606.30560](https://arxiv.org/pdf/2606.30560)
- User-initiated steps hit the prefix cache less than tool-result steps in the same traces (84.4% against 97.5%); the paper explains this by idle time beyond the eviction window. — [arXiv 2606.30560](https://arxiv.org/pdf/2606.30560)
- A second trace (3.7 months, 12K sessions, 13 harnesses) [abstract]: tool bursts separated by long user idle periods; prefix reuse is broken by those pauses *and* by harnesses changing the context; 15 minutes of retention catch most reuse. — [arXiv 2612.11778](https://arxiv.org/abs/2612.11778)

### Inferences
- Own calculation, our speeds: 25,000-95,000 tokens at 150-450 tok/s take 56 s (best) to 633 s (worst). The median human wait (84 s) covers 12,600-37,800 tokens, the P90 wait (1,236 s) covers 185,000 or more. **So in about half of all turns the read is not finished when the user answers. What was read must survive the interruption, or the feature fails exactly where it is needed.** (TraceLab's users drive coding agents; chat users may differ.)
- Tool pauses are far too short to read a second, thinking-free copy: 13.6 s at P90 are 2,000-6,100 tokens, 0.3 s at the median are under 140.

### Gaps
- **Not verified:** InferCept and KVFlow (our search returned a link, arXiv 2507.07400, but no title or text), "sleep-time compute", and any product feature called "idle-time compaction". This says nothing against them; the search budget ended.
- No engine (llama.cpp, vLLM, SGLang, Ollama, oMLX) was found that re-reads a thinking-free history in idle time. Absence was not proven: the developer index and page scraper were out of credits and the web search gave titles only.

## How do they cancel the background work, and what do energy and wrong guesses cost?

### Takeaway
All published schemes cancel *cooperatively*: a flag, checked at a safe boundary. The boundary sets the wait. Wrong guesses cost energy and never correctness, provided any change of the history invalidates the prepared state. With our big pieces the boundary matters more than in any paper. RustingStrata already stops after a piece and keeps what was read (patch 39).

### Cited Findings
- **Speculative Pre-Positioning** [body]: background work is best effort at the lowest priority and yields to any request. Any shift, rollback or new data clears the prepared result, so nothing stale is served. — [arXiv 2606.29565](https://arxiv.org/html/2606.29565)
  - Hit rate = r/(1+r), r = queries per history change; measured 0.13-0.78 on a live trace. — [same](https://arxiv.org/html/2606.29565)
  - Energy: 63.8 J per short pre-position; board power 117.6 W idle, 500.1 W in a continuous loop. With half the work unused, about 191 W average is wasted in that loop. — [same](https://arxiv.org/html/2606.29565)
- **FlowPrefill** (arXiv 2602.16603) [page]: sets a signal that the running prefill checks after each *operator*; the running kernel is never killed, the request is not split, and its execution state is kept for resuming. Blocking stayed below 4.5 ms, 3.5-4.2x less than with checks between layers. It names kernel launches, repeated KV access and poorly used compute as the price of small chunks. — [arXiv 2602.16603](https://arxiv.org/html/2602.16603)
- **RustingStrata 1.9.1 with our patches already has most parts** [local, read in the source, not run: `/home/claude/bun-engine/third_party/rustingstrata`; [overview of the patches](https://github.com/BenediktChlopik/bun-engine/blob/main/RUSTING_PATCHES.md), link not opened]:
  - **Patch 39** (`STRATA_DROP_GONE=1`, set): when a client hangs up, the read stops after the piece in progress, and **what was read stays** for a second try. Our README calculates (not measured) 6-13 s for a piece of 2,048 tokens on a GTX 1660 and about 15 s for up to 4,096 on an RTX 2060. Tried on a simulated card only. An idle read is the same case: a request whose client is "gone" as soon as a real one arrives.
  - **Patch 31** (`STRATA_KEEP_TURNS=1`, set): a state where a turn began; the last two per chat, 66 MB each (`keep_turn`, `src/gpu_model.rs`, line 4682 ff.).
  - **Patch 21** (`STRATA_CKPT=1`, off): states inside a prompt every 4,096 tokens; at most 8 per slot in RAM or 32 on the SSD. When full, it removes the one whose neighbours lie closest together, so they stay spread out (`trim_branches`, line 4656 ff.).
  - With one slot, the server loop waits for requests in steps of 200 ms and does nothing on a timeout (`src/main.rs`, line 6300 ff.). That is a natural place for "read one piece, then look again". The loop for several slots (`serve_slots`) is separate.
- **Strata (the C++ engine) as a comparison** [local: `/home/claude/bun-engine/third_party/strata`]: `BYIELD` lets a long read give way at a chunk boundary and go on later from its slot (`docs/BATCHING.md`, lines 231-234). `STOP` between two layers is faster, but a cancelled batched read keeps nothing except earlier checkpoints (`engine/src/prefill/prefill.cpp`, line 6229 ff.). [Repository](https://github.com/Niko1221/Strata)
- **Tandem** (phone NPU) [page] drops the active power votes after 3 s without work; waking costs 2-4 ms, and a request after a 30 s pause 21 ms more. Screen-off standby falls from 0.76 to 0.22 W. — [arXiv 2610.26660](https://arxiv.org/html/2610.26660)

### Inferences
- Own calculation, waiting for a chunk to end at 150-450 tok/s: 8,192 tokens = 18-55 s, 2,048 = 4.6-13.7 s, 512 = 1.1-3.4 s. Stopping at a piece boundary (patch 39) is therefore *not* "at once" with pieces of 2,048 or more. Stopping between layers would be, but it throws the piece in progress away, and the recurrent state must be put back to the start of that piece.
- **The best cancel is no cancel.** If the arriving prompt starts with the text being read in the background, turn that read into the foreground read and append the new tokens. A stop is only needed if the request diverges before the position already reached, or is a different conversation. No source describes this explicitly; it follows from the prefix property.
- Upper bound for waste per turn: (extra power under load) x (read time). Example: 100 W for 5 minutes = 30 kJ = 8.3 Wh. The 100 W are an assumption, not a measurement of our cards.

### Gaps
- No source measures how often a user edits, regenerates or never answers. TraceLab only gives the length of waits that did end.
- No energy or temperature figures for a 6 GB desktop card or for CPU-offloaded experts.

## Where do Marconi and its successors put checkpoints, and what do they gain?

### Takeaway
Marconi (2024): at most two states per sequence, one at a branch point and one after the last generated token. Newer work corrects this for chats that drop thinking: the state after the reply is *never* reused; the useful ones are at the **end of the prompt** and at the **place where consecutive prompts really diverged**. A few well-placed checkpoints beat a dense grid. For Gated DeltaNet there is now also an approximate way without checkpoints.

### Cited Findings
- **Marconi** (arXiv Nov 2024) [body]:
  - Admits up to two states per sequence: after the last decoded token, and at a prefix found to be shared by inserting the coming request into the radix tree before prefilling it. A pure input prefix pays off from its third occurrence, because the second one only reveals it. — [arXiv 2411.19379](https://arxiv.org/html/2411.19379v3)
  - Token hit rate against a state every 32 tokens (vLLM+): 4.5x (LMSys), 7.3x (ShareGPT), 34.4x (SWE-Bench) better on average. The dense rule loses because it fills the cache with states nobody uses. — [same](https://arxiv.org/html/2411.19379v3)
  - Against the same placement with plain LRU (SGLang+), on one SWE-Bench trace: 32.7% against 16.4% hit rate. With hardly any or with plenty of cache the advantage shrinks. — [same](https://arxiv.org/html/2411.19379v3)
  - Implementation hint: state taken at an existing chunk boundary before the target costs almost nothing; an exact position needs a second pass. — [same](https://arxiv.org/html/2411.19379v3)
- **StateTier** (4 Dec 2026, Qwen3.5 and Nemotron on SGLang) [body]:
  - **In its multi-turn traces no checkpoint from the end of a reply was ever restored**; the next turn shares only the previous *prompt*. Restores came from prompt ends and from chunk boundaries inside prompts. This contradicts Marconi's "last token" rule for such chats. — [arXiv 2612.07603](https://arxiv.org/html/2612.07603)
  - Stored states in **int8 with one scale per value row**, the running state stays fp32: 27-28% of the size (Qwen3.5-9B 49.1 to 13.5 MiB, 27B 146.8 to 39.9 MiB). MATH-500 when every request resumes from an int8 state: +0.2 points on both Qwen models, within noise. — [same](https://arxiv.org/html/2612.07603)
  - One scale per *key column* is the wrong axis: agreement of the next agent action drops from 80% to 46% on Qwen3.5-9B. A bf16 *running* state costs 11 points on MATH-500. — [same](https://arxiv.org/html/2612.07603)
  - Eviction value of a checkpoint = uses x (tokens saved compared with the next older checkpoint) / (bytes freed), plus an ageing term. — [same](https://arxiv.org/html/2612.07603)
- **Tandem** (Oct 2026, Qwen3.5 on phones, compared with llama.cpp) [page]:
  - Rule: save at the longest common prefix of the new prompt and the cached tokens, only if it lies at least 32 tokens past the restored checkpoint; at most one per request. — [arXiv 2610.26660](https://arxiv.org/html/2610.26660)
  - llama.cpp's stock rule in that paper: user-message boundaries plus about 516 and 4 tokens before the prompt end. — [same](https://arxiv.org/html/2610.26660)
  - Tokens read per step: stock 539, Marconi's branch points 477, Tandem 443-464 (varies by section), a pure KV cache would need 428. On held-out text Marconi (439) and Tandem (441) are equal. — [same](https://arxiv.org/html/2610.26660)
  - State 50.25 MiB; eight checkpoints per slot, and more did not reduce work; *one* already gave the full 28% gain over llama.cpp. — [same](https://arxiv.org/html/2610.26660)
- **Sparse Prefix Caching** (arXiv 2605.05219) [abstract]: computes the best positions for a fixed number of checkpoints from the distribution of overlap lengths (exact dynamic program, O(NM)). At least as good as block caching with fewer checkpoints, with the largest gain at small budgets. No figures in the abstract. — [arXiv 2605.05219](https://arxiv.org/abs/2605.05219)
- **SGLang's built-in rule**, as described by SuffixReplay [page]: every 8,192 tokens, at request ends (aligned to 256), and where a prefix first serves a branch. — [arXiv 2609.33477](https://arxiv.org/html/2609.33477)
- **PrefixChain** (30 Nov 2026) [abstract]: stores checkpoints like video, full states plus low-rank differences; 31.3-55.7x smaller, mean TTFT up to 5.03x lower than SGLang, vLLM and Marconi. Needs offline profiling. — [arXiv 2611.40264](https://arxiv.org/abs/2611.40264)
- **DASC** (31 Aug 2026) [abstract]: stores only the slowly forgetting parts of Gated DeltaNet states; 1.32-2.22x smaller, TTFT 16.1-42.0% lower. — [arXiv 2608.30386](https://arxiv.org/abs/2608.30386)
- **Approximate, without checkpoints:**
  - **Tail-Replay** (31 Aug 2026) [body]: keeps the exact KV and the attention layers' output vectors, then rebuilds each group of three linear layers from zero with only the last 5-10% of the prefix. Quality against a full read on Qwen3.6-27B: 96.2% (LongBench) and 99.8% (RULER) at 5%. TTFT at 32K: 3,605 to 252 ms on an H100. — [arXiv 2608.30310](https://arxiv.org/html/2608.30310)
  - **SuffixReplay** (27 Sept 2026) [page]: replays min(5% of the prefix, 256 or 512) stored vectors, about 2.2 KiB per token on Qwen3.5-4B and 9.4 on 27B. Qwen3.6-27B keeps 99.1% / 100%; OLMo-Hybrid only 95.9% / 91.4%. Median TTFT 15-70% lower on branching work, no gain on plain continuation. — [arXiv 2609.33477](https://arxiv.org/html/2609.33477)
- **PORTAL** (2612.19499) [body], the only paper seen that tests **Qwen4-35B-A3B**: hides old spans from attention without changing the prompt, so nothing is read again. On its 36K trace 79.5% fewer tokens read and 38.9% lower mean TTFT. The recurrent state still contains the hidden text, so the result is not the same as removing it. — [arXiv 2612.19499](https://arxiv.org/html/2612.19499)
  - It also says that Qwen4's attention layers are sparse and pool every 16 keys into a block key. — [same](https://arxiv.org/html/2612.19499)
- **llama.cpp, issue 22384** (Qwen3.5/3.6-27B, RTX 3090) [page]: the full history was read again each turn, 12,146 tokens in about 11 s; with the reporter's change 31 tokens in 115 ms. The maintainer rejected the change and recommended `preserve_thinking`; another user still saw full re-reading with it on. — [llama.cpp #22384](https://github.com/ggml-org/llama.cpp/issues/22384)

### Inferences
- **Checkpoints alone cannot solve our case.** The removed thinking lies early in the last user turn (after the first reply of the tool loop). The best exact checkpoint is right before it, and everything after must be read again. Checkpoints limit the damage; only an idle read, or an approximate method, removes it.
- Tail-Replay and SuffixReplay do not fix it either on their own: they rebuild a state at a point *up to which the text is unchanged*. They would replace checkpoints, not the re-read.
- If attention keys are pooled in blocks of 16, a cut in the KV at a position not divisible by 16 needs the last block rebuilt. Check in the engine before reusing KV after a yield.

### Gaps
- No paper compares placement rules on histories with removed thinking; StateTier's remark is an observation on its traces, not an experiment on this question.
- FrontierReplay (arXiv 2611.26020) and HiState (2610.41508) are already in RustingStrata as patch 21 according to our README; we did not open the papers here. Our README notes "no gain on an RTX 2060", which was not a test of thinking removal.

## Are there results for memory-limited single-user PCs?

### Takeaway
Not for this feature. The nearest are phones (Tandem) and one llama.cpp report on an RTX 3090. Everything else was measured on H100, H800 or A100 cards.

### Cited Findings
- Tandem: one user, about 50 MiB state, OnePlus 13T: 28% less time per text step, 10.1 J per step against 15.1 J with llama.cpp on the same NPU. The checkpoint rule alone brought 9% (LFM2) and 12% (Granite-4.0-H). — [arXiv 2610.26660](https://arxiv.org/html/2610.26660)
- Checkpoint copy costs on home hardware, for Strata with the 118 MB state of Qwen3.8-Flash-Next [local: `third_party/strata/docs/DETAILS.md`, line 1940 ff.; reported by contributors, not checked by the project]: 104-105 ms per save on a PCIe Gen2 x4 card, 34-35 ms with `STRATA_CKPT_ASYNC=1`; on an RTX 3090 73.2 to 62.4 ms. [Strata](https://github.com/Niko1221/Strata)
- llama.cpp on an RTX 3090: see issue 22384 above. — [llama.cpp #22384](https://github.com/ggml-org/llama.cpp/issues/22384)

### Inferences
- A save of about 66 MB costs well under 0.1 s, against 2.3-6.8 s for reading 1,024 tokens. For us checkpoints are limited by RAM, not by time.

### Gaps
- No measurement with experts in system RAM, where idle reading also loads the CPU and pushes the reply's experts out of the cache on the card. This must be measured on our cards.

## Which design rules follow for RustingStrata?

### Takeaway
Read the thinking-free history as soon as the final answer is done; if the next request matches, take the running read over instead of cancelling it; stop so that finished chunks survive; keep four or five states, not a grid.

### Cited Findings
- Basis: lowest priority and invalidation by any change ([2606.29565](https://arxiv.org/html/2606.29565)); cooperative stop with kept progress ([2602.16603](https://arxiv.org/html/2602.16603)); prompt end instead of reply end, int8 at rest ([2612.07603](https://arxiv.org/html/2612.07603)); real divergence point, few checkpoints ([2610.26660](https://arxiv.org/html/2610.26660)); median wait 1.4 min ([2606.30560](https://arxiv.org/pdf/2606.30560)).

### Inferences
**When to start**
1. Only after a reply that ends the turn (no tool call) and only with `preserve_thinking=false`. During a tool loop the thinking stays, so there is nothing to prepare.
2. Start after a short quiet time (suggestion: 1-3 s, not from a source), so that automatic title or summary requests go first. Skip it below roughly 1,000 tokens.
3. Target text: the history rendered by the same template *without* thinking, up to and including the header of the next user message. Compare token by token with the real request; never assume equality.
4. Learn per client: if the last prediction did not match (client sends thinking back, reorders tool arguments, compacts), do not start for that chat until one matches again.

**How to stop**

5. Request arrives and matches: no stop, continue as the foreground read with the new tokens appended.
6. Request does not match or belongs to another chat: stop between layers, and keep everything up to the last finished chunk (KV plus state). Patch 39's stop at the end of a piece already does the keeping. A stop inside a piece also needs a copy of the state from the start of that piece (66 MB, one buffer, overwritten each time).
7. Use smaller chunks in the background than in the foreground if the speed loss is acceptable; measure 512, 1,024, 2,048 and 4,096. Nobody is waiting, but the chunk decides how much a stop loses.
8. Continue an interrupted read at the next quiet time; do not start again.

**What to keep (per chat)**

9. (a) end of the system prompt, (b) **directly before the last user message** (edit), (c) end of that message's first prompt, before the first thinking (regenerate, and the start of the idle read), (d) newest point of the idle read, overwritten as it advances, (e) optionally the last measured divergence point. No state after the reply, except with `preserve_thinking=true`.
10. The KV after (c) is replaced by the thinking-free version. Regenerating the *last* step of a tool loop then needs a new read; accept that or keep the old branch in RAM or on the SSD while there is space.

**Memory** (own calculation, 66 MB per state)

11. Five states: 330 MB, about 90 MB in int8 (27-28%). A state every 4,096 tokens over 95,000 tokens: 24 states, about 1.6 GB, or 0.44 GB in int8. On 16 GB RAM the five targeted states are the better choice. Patch 31 already keeps two of them (turn starts). If int8: one scale per value row, running state untouched.

**Limits**

12. Read a prepared history once; when finished, go fully idle. Add a switch, and a limit such as "not on battery" or "not above a set card temperature". Under a wrong guess the loss is one read's energy.
13. Exactness: a finished idle read is the same computation as today's re-read. With different chunk borders the bits can still differ, so compare the answers with a cold read.

**What to measure:** share of turns whose idle read was finished / partly used / wasted; tokens still read after the user's message (P50, P90); time from request to stop; first token with and without; card power and temperature; writing speed of the next reply (expert cache). Expected first token when finished: restore plus only the new message.

### Gaps
- Rules 2, 4, 5, 7 and 12 are our own and need tests; no source gives values for a PC like ours.
