# Papers: dropping finished thinking from a running chat without re-reading the text behind it

Status 29 December 2026. How each source was read is marked:
- **[full]** = body passages, tables or page read (index passages or WebFetch answer)
- **[abstract]** = only the abstract was read
- **[title]** = only seen as a title in a search result

Most of these are recent arXiv preprints; nothing here was reproduced. All "Inference" items are mine and untested.

## Which papers evict or mask finished thinking / finished spans from the KV cache?

### Takeaway
The closest match is PORTAL (Dec 2026): it hides old spans from attention, keeps the KV rows, positions and recurrent state, reads nothing again, needs no training, and was **measured on Qwen4-35B-A3B-FP8**. There it scored as well as or better than cutting the text and re-reading. But it hid old tool outputs and low-value messages, not thinking. Most "thinking eviction" papers either need training or compress thinking *while* it is being used, which is a different and harder problem.

### Cited Findings

**A. Stock model, no training, middle span removed, nothing read again**

- **PORTAL (2612.19499) [full]**
  - KV/positions: the prompt is sent unchanged with a visible/hidden flag per token. Attention sees only visible rows. Rows keep their original RoPE positions (a gap). — [PORTAL](https://arxiv.org/html/2612.19499)
  - Recurrent layers: checkpoints cannot be masked token by token, so they are left intact along the full original prefix, i.e. the state is *not* cleaned. — [PORTAL](https://arxiv.org/html/2612.19499)
  - Qwen4 detail: its attention layers are Qwen Sparse Attention (QSA). An indexer pools keys in blocks of 16 tokens and picks the top blocks. PORTAL removes fully hidden blocks *before* the top-k choice, and filters hidden tokens out of partly visible blocks. — [PORTAL, App. A.5](https://arxiv.org/html/2612.19499)
  - Qwen4-35B-A3B-FP8, pass rate % / cache hit rate % ("Delete" hides tool outputs older than the last 3 rounds; "SGLang" = really cut and re-read) — [PORTAL, Table 6](https://arxiv.org/html/2612.19499):

    | Method | SWE-bench Lite | SWE-bench Verified |
    |---|---|---|
    | Full history | 50.33 / 97.85 | 61.40 / 97.81 |
    | Delete, re-read | 44.00 / 87.17 | 55.00 / 87.28 |
    | Delete, masked | 50.00 / 97.38 | 56.00 / 97.44 |
    | Headroom, re-read | 53.33 / 89.37 | 60.40 / 89.67 |
    | Headroom, masked | 52.33 / 97.57 | 61.00 / 97.54 |

  - Same model, tau2-bench: full 40.65, re-read 38.13, masked 41.01. AppWorld: 73.21 / 73.81 / 76.19 (the header of this part was garbled in extraction, so check the columns before quoting). — [PORTAL, Table 6](https://arxiv.org/html/2612.19499)
  - Same model, 36K-token replay: uncached tokens 2.06M -> 0.42M, mean TTFT 249.2 -> 152.2 ms, decode time per token unchanged (4.84 vs 4.85 ms). — [PORTAL, Table 7](https://arxiv.org/html/2612.19499)
  - Other hybrids, SWE-bench Verified, "Delete" policy, re-read vs masked (full history): Qwen3.8-27B 53.8 vs 60.4 (71.6); Qwen3-Coder-Next 35.0 vs 35.8 (42.4); Kimi-Linear 17.6 vs 22.8 (23.2). — [PORTAL, Table 5](https://arxiv.org/html/2612.19499)
  - Code: no repository link found in the parts read. Built on SGLang.

- **AKV / "Cache Engineering for Agents" (2610.28577) [full]**
  - Two operations: `drop` (rows leave attention, positions stay) and `repos` (kept keys are re-rotated to 0..r-1, values are copied). No re-prefill. — [AKV](https://arxiv.org/abs/2610.28577)
  - It is one of the few papers that tests **dropping reasoning** directly. GPT-OSS-120B, first 100 tasks, score on BrowseComp-Plus / SWE-bench — [AKV, Table 3](https://arxiv.org/abs/2610.28577):

    | Strategy | repos | BCP | SWE |
    |---|---|---|---|
    | Standard | no | 56.0 | 41.0 |
    | Tool drop | no | 55.0 | 41.0 |
    | Tool drop | yes | 62.0 | 41.0 |
    | Reasoning drop | yes | 56.5 | 36.5 |
    | Both | yes | 56.5 | 34.5 |

  - The authors also find that old tool responses get less attention per token than old reasoning. — [AKV, App. A.4.3](https://arxiv.org/abs/2610.28577)
  - Code: https://github.com/thu-nics/AKV (licence not checked). According to PORTAL it has no hybrid-model support. — [PORTAL](https://arxiv.org/html/2612.19499)

- **Context Language Models + Suffix Cache Reuse (2609.37725) [abstract]**: the model edits its own context as a file. Suffix Cache Reuse cuts server compute by a further 35% against standard SGLang at matched performance. A follow-up paper describes the mechanism as adjusting the positions of the surviving tokens' cached keys. — [CLM](https://arxiv.org/abs/2609.37725), [Editable Video Context](https://arxiv.org/abs/2611.18718)

**B. Stock model, cheap repair of the text behind the cut**

- **Budgeted KV-Cache Repair / SUR (2610.17338) [abstract]**: exactly our situation (obsolete text deleted, later rows still conditioned on it). Re-reading only 2-5% of the text behind the cut, chosen as coherent regions, recovers strongly; at 5% it is near full recompute on four multi-hop QA sets. Five models; hybrids not mentioned. — [SUR](https://arxiv.org/abs/2610.17338)
- **Contiguity, Not Importance (2609.17983) [abstract]**: a contiguous window right behind the edit recovers at least 0.94 of the answer margin and beats importance-based selection; 13-21x faster than full re-prefill. The advantage largely disappears when the relevant text sits far behind the edit. — [Contiguity](https://arxiv.org/abs/2609.17983)
- **Models Take Notes at Prefill (2606.17107) [abstract]**: later rows already store conclusions drawn from an earlier field; the field's own rows drive under 1% of the decision. An appended correction note can update the model without breaking the prefix. — [Notes](https://arxiv.org/abs/2606.17107)

**C. Needs training**

- **MEMENTO, block summaries (2604.09852) [abstract]**: the model writes a short summary per thinking block, then the block is masked. Two-stage SFT, 228K public traces, Qwen3/Phi-4/Olmo 3 at 8-32B, about 2.5x less peak KV, vLLM extension. Key finding: the summary's KV rows carry hidden information from the removed block; without that channel AIME24 drops 15 points. — [MEMENTO](https://arxiv.org/abs/2604.09852)
- Name clash: a second **MEMENTO (2612.10360) [abstract]** is a training-free eviction method for multi-turn use. It nearly matches full cache on BrowseComp-Plus and SWE-bench Verified with as little as 12% of the KV (Muse-Glimmer-30B). — [MEMENTO-2](https://arxiv.org/abs/2612.10360)
- **AbridgeKV (2610.20641) [abstract]**: trained; compresses each finished block into learned pause tokens. States that untrained models generate longer, often to the length limit, once rows are removed. — [AbridgeKV](https://arxiv.org/abs/2610.20641)
- **SideQuest (2602.22603) [abstract]**: the reasoning model itself decides what to drop, as a side task; trained with 215 samples; up to 65% lower peak token usage on agent tasks. — [SideQuest](https://arxiv.org/abs/2602.22603)

**D. Token-level eviction inside running thinking (different problem)**

- **ThinKV (2510.01290) [abstract]**: quantises and evicts by thought type; near-lossless with under 5% of the KV on R1-Distill, GPT-OSS, AceReason. — [ThinKV](https://arxiv.org/abs/2510.01290)
- **Crystal-KV (2601.16986) [abstract]**: keeps the thinking rows that the *answer* attends to, evicts the rest. The idea fits finished thinking. — [Crystal-KV](https://arxiv.org/abs/2601.16986)
- Contradiction: a memory-hierarchy paper reports accuracy collapsing to 0-2.5% when half the cache is evicted, and only 0-32% for its R-KV reproduction. Its alternative moves rows to CPU RAM instead of deleting them. — [Not All Thoughts Need HBM](https://arxiv.org/abs/2605.09490)
- **GateSight (2610.14754) [abstract]**: made for Gated DeltaNet hybrids; small MLPs trained once on generic text score KV rows from the recurrent gates. Up to 98.8% of full-cache semantic accuracy at a 10% budget on Qwen3.8 hybrids (27B, 125B). — [GateSight](https://arxiv.org/abs/2610.14754)

**E. Status of the papers named in the assignment**

- Confirmed with abstract: MEMENTO, ThinKV, Crystal-KV (above).
- Confirmed as a title only: Thread Inference Model / TIMRUN is [2507.16784](https://arxiv.org/abs/2507.16784v1); [Think Clearly, 2507.08806](https://arxiv.org/pdf/2507.08806); [LightThinker++, 2604.03679](https://arxiv.org/pdf/2604.03679), a successor to LightThinker.
- Seen only as references or baselines inside papers read: R-KV, StreamingLLM, EPIC, CacheBlend, Block-Attention.

### Inferences
- Option B is no longer speculative for this model: PORTAL did "hide rows, keep gap, keep recurrent state" on Qwen4-35B-A3B and matched or beat a real re-read in 5 of 6 comparisons (Headroom on SWE-bench Lite was 1 point lower). Differences of 1-3 points may be noise.
- For RustingStrata the QSA indexer matters: hidden 16-token blocks must be removed from the *index*, not only from attention, or they consume the top-k budget.
- Hiding is safer than physically deleting rows: deletion shifts the 16-token block borders and would force new pooled keys. Hidden rows could be freed or moved to RAM later.
- Reasoning drop is the riskier drop: AKV lost 4.5 points on SWE-bench with it, while tool drop lost none (100 tasks, one model, not hybrid).

### Gaps
- No paper found that hides *finished thinking of earlier user turns* on a Gated DeltaNet hybrid and measures quality. This exact combination must be tested locally.
- PORTAL's Qwen4 figures are for FP8 weights on H100 cards. Nothing was found for a 3-bit file (UD-IQ3_XXS) or 6 GB cards; the token savings carry over, the quality figures need a local check.
- InftyThink, PENCIL, KVLink, Cache-Craft: not verified in this run (call budget). TIMRUN, Think Clearly and LightThinker: content, code and licence not read.
- Licences of AKV and PORTAL code not verified.

## Cutting a middle span: re-indexed RoPE or a gap?

### Takeaway
Both work without re-reading. Closing the gap often helps on pure-attention models with heavily thinned caches; keeping the gap is what was validated on Qwen4. Start with the gap and treat re-indexing as a second experiment.

### Cited Findings
- **RoPERelay (2610.21126) [abstract]**: closes the gaps by rotating cached keys back and forward to compact positions. Better in 32 of 36 comparisons (two models, six selectors, three long-term-memory tasks). Best quoted case: Llama-3.1-8B with BM25 on LongMemEval-S, 23.6% -> 35.4%. Overhead about 1-3%. — [RoPERelay](https://arxiv.org/abs/2610.21126)
- **AKV [full]**: with tool drop, re-indexing changed BrowseComp-Plus from 55 to 62 and SWE-bench not at all (41 = 41). The authors explain the gain by runs that would otherwise hit the position limit. — [AKV, Table 3](https://arxiv.org/abs/2610.28577)
- AKV formula: K_new = R(p_new) * R(p_old)^-1 * K_old, V unchanged; not bit-identical to recomputing because of rounding. — [AKV, App. A.1.2](https://arxiv.org/abs/2610.28577)
- **Positions Are Not Facts (2609.33759) [abstract]**: moving existing states has little effect; *rebuilding* later states without the old record lowers accuracy on questions about the past by 20-41 points. Masking made all eight models favour the new value, but six lost complete answers through unit errors or failure to stop. — [Positions Are Not Facts](https://arxiv.org/abs/2609.33759)
- **PORTAL [full]** keeps the gap, including on Qwen4 (results above). — [PORTAL](https://arxiv.org/html/2612.19499)
- **HYPIC [full]** rotates keys on Gated DeltaNet hybrids (K_b = R(b-a) * K_a, V untouched). — [HYPIC](https://arxiv.org/html/2607.01299)
- Qwen4-35B-A3B: native context 1,048,576 tokens, attention head dimension 256, rotary dimension 64. — [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### Inferences
- With a 256K window on a model with a 1M native range, a gap does not hit the position limit, so AKV's main reason for re-indexing does not apply here.
- A gap also keeps the original rows reusable if the client later sends the thinking again.

### Gaps
- No gap-versus-re-index comparison on a Gated DeltaNet hybrid was found.

## KV cache with a cut while the recurrent state still remembers the cut tokens; can the state be edited?

### Takeaway
There is a known failure: if the *start* of the KV cache is evicted and the recurrent state is kept, hybrids fall into loops (ReSink). A cut in the middle that keeps the system prompt is much less exposed. The left-over memory in the state seems to matter little for the answer. The Gated DeltaNet update is linear in the state, so removing a span is possible in algebra, but no paper was found that tests it for deletion.

### Cited Findings

**The failure mode**
- **ReSink (2612.32186) [full]**: evicting old KV while carrying a valid recurrent state causes repetition loops across nine hybrid families; pure-attention models stay stable. Cause: from a zero state, the first token becomes an attention "sink"; with a carried state the first token after the seam looks like an ordinary token and no sink forms. — [ReSink](https://arxiv.org/html/2612.32186)
- Fix: compute only the token at the seam from a zero state (short convolution *and* recurrent matrix); pass the real state on to all later tokens. No training, no extra rows, under 0.7% latency. — [ReSink](https://arxiv.org/html/2612.32186)
- Both parts are needed: on Qwen3.8 with all KV removed, isolating only one gives 2.47% or 2.20%, both together 31.33%. — [ReSink, Table 2](https://arxiv.org/html/2612.32186)
- Qwen3.6-35B-A3B (Gated DeltaNet MoE, sibling of our model) with **all** old KV removed: valid SWE commands 85% -> 100%, valid JSON 25% -> 100%, loops in thinking 56.3% -> 0.0% with ReSink. — [ReSink, Table 12](https://arxiv.org/html/2612.32186)
- Same model, LongBench QA / RepoBench: all KV removed 7.73 / 40.68 -> 18.87 / 53.97; 5% window 12.31 / 44.44 -> 20.05 / 54.98. — [ReSink, Table 1](https://arxiv.org/html/2612.32186)
- Early thinking dropped *during* thinking (Qwen3.8-27B, sliding window), GSM8K / MATH-500 / HumanEval: full KV 97.5 / 78.1 / 93.9; plain eviction 86.0 / 54.4 / 61.6; ReSink 87.5 / 58.4 / 70.7. The loss stays large even with the fix. — [ReSink, Tables 5 and 11](https://arxiv.org/html/2612.32186)
- Eviction methods that naturally keep token 0 still gain from ReSink in most cells (QA lead in 9 of 12). — [ReSink, App. D](https://arxiv.org/html/2612.32186)

**How much does the old state matter?**
- **Compute, Commit, Retrieve (2612.23920) [abstract]**: on exact retrieval in four hybrids, swapping the final recurrent state flips *no* answer. Keeping only the changed KV preserves 70-93% of the effect. What recurrence contributes is already written into the KV rows. — [CCR](https://arxiv.org/abs/2612.23920)
- **Do Linear Layers Really Remember? (2612.20573) [abstract]**: with the attention cache of the prefix masked, all tested 75% hybrids and Qwen3.5-4B drop to zero exact recall. — [CW-KDN](https://arxiv.org/abs/2612.20573)
- **How Linear Attention Remembers (2609.33093) [abstract]**: facts in the state are coupled with each other, and targeted editing gets worse as memory load rises. — [HLAR](https://arxiv.org/abs/2609.33093)

**Composing or rebuilding a state**
- **HYPIC (2607.01299) [full]**: each Gated DeltaNet token acts as T_i = g_i (I - b_i k_i k_i^T). For a segment C: S_after = T_C * S_before + S_(C|0). Both parts are cached per segment. — [HYPIC](https://arxiv.org/html/2607.01299)
  - Size 31.4 MB per segment for all 30 linear layers of Qwen3.5-35B-A3B; building it adds 5.2-6.7% to the forward pass; applying it does not depend on segment length. — [HYPIC](https://arxiv.org/html/2607.01299)
  - Exact algebra for equal inputs; in practice inputs differ, with a mean state drift of 8.92% (Qwen3.5-35B-A3B). — [HYPIC](https://arxiv.org/html/2607.01299)
  - 8 tokens at each seam are recomputed. Quality on Qwen3.5-35B-A3B: 0.47 points *above* full recompute; Qwen3.5-122B: 0.56 below. — [HYPIC](https://arxiv.org/html/2607.01299)
  - Warning: simply adding cached states without the T operator or attention repair loses 66.9% of the score. — [HYPIC](https://arxiv.org/html/2607.01299)
  - Code: https://github.com/redai-studio/HYPIC (code licence not stated in the paper). Deleting a segment is not described.
- **LinearKV (2608.11231) [abstract]**: disagrees on the need for exact composition; one cached state is enough. On two Gated DeltaNet models both approaches tie (up to 92% of full quality); on Mamba-2 exact composition is worse (46.6% vs 86.8% under EPIC). — [LinearKV](https://arxiv.org/abs/2608.11231)
- **Tail-Replay (2608.30310) [abstract]**: Gated DeltaNet forgets old input, so the state is rebuilt by replaying only the last 5-10% of the prefix; 92.8-99.9% of full quality on LongBench and RULER, three Gated DeltaNet hybrids, stock models. — [Tail-Replay](https://arxiv.org/abs/2608.30310)
- **SuffixReplay (2609.33477) [abstract]**: same idea from stored layer inputs; 91.4-100% of full quality; Qwen3.5-4B, Qwen3.6-27B-FP8, OLMo-Hybrid-7B. — [SuffixReplay](https://arxiv.org/abs/2609.33477)
- **ReplaySSM (2610.13778) [abstract]**: keeps recent inputs instead of eager state updates, which gives cheap rollback. Useful for short undo, not for long spans. — [ReplaySSM](https://arxiv.org/abs/2610.13778)

**Exact route: checkpoints**
- **Obligo (2612.30793) [abstract]**: predicts where the next prompt will diverge and saves a recurrent checkpoint just before it. On live tau2-bench Retail tasks with rolling edits this cut recovery loss by 60% and wall time by 15%, with comparable task reward. Tested on Qwen3.5 and Nemotron-H. — [Obligo](https://arxiv.org/abs/2612.30793)
- **WEAVE (2611.36893) [abstract]**: compresses recurrent checkpoints up to 4.26x without training; tested on Qwen3.5-35B-A3B. — [WEAVE](https://arxiv.org/abs/2611.36893)

### Inferences
- In option B the system prompt and earlier turns stay in the KV cache, so the original sink stays. ReSink's collapse mainly concerns caches whose start is gone. PORTAL's stable Qwen4 results fit this. ReSink remains a cheap safety net if loops appear.
- **Untested idea, exact in the algebra: keep a second "clean" state.** During the tool loop, freeze S' while the model thinks. After each segment that will be kept, update S' <- T*S' + (S_end - T*S_start), then discard T. At the end of the turn S' is the state with the direct contribution of thinking removed, at no waiting time. Extra cost by HYPIC's numbers: one more state, one T (about 31 MB) and roughly 5-7% while reading. The kept tokens' own k, v and gates were still computed with thinking visible, so it is not identical to a re-read.
- Do this only if tests show harm. CCR and LinearKV suggest that a stale state changes little.
- Middle way: hide the rows, then replay the last 5-10% of the shortened history to refresh the state. For 95,000 tokens that is 4,750-9,500 tokens, i.e. about 11-63 s at 150-450 tokens/s instead of about 3.5-10.5 min.

### Gaps
- No paper found that subtracts a span from a Gated DeltaNet state, or that measures behaviour after deleting *thinking* while the state keeps it.
- ReSink: exact wording of rules 1-3, limitations and a code link were not reached (page truncated). The rule above comes from the abstract and the ablation.
- Quality figures for replay come from retrieval and QA benchmarks, not from agent coding.

## Does dropping earlier thinking cost quality in multi-turn or agent use?

### Takeaway
Evidence leans towards keeping it for agent work, with real disagreement. **Qwen4 ships with `preserve_thinking` on by default**, so `false` departs from the vendor default, and keeping it on removes the whole re-read problem for free.

### Cited Findings
- Qwen4-35B-A3B model card: thinking mode with `preserve_thinking` enabled is the default. The card gives no reason and does not describe the off case. Licence Apache-2.0. — [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- Sparse attention there has a budget of "512 blocks or 2048 tokens". — [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Think or Remember (2611.10982) [abstract]**: in live reruns, dropping earlier reasoning cuts correct HotpotQA answers by 9-23 points on four models. On recorded Qwen3-8B runs, dropping costs 1.74x as much as keeping when the server reuses its generated states, but 0.34x when it reuses nothing. — [Think or Remember](https://arxiv.org/abs/2611.10982)
- **Hidden Costs of Forgetting (2610.35496) [abstract]**: 9,400 runs on SWE-bench Verified. Deleting up to 100% of old reasoning text can preserve effectiveness, but only with a *delay*; immediate deletion hurts clearly. With cache-aware pricing, none of 42 setups was cheaper, because each deletion breaks the prefix. — [Hidden Costs](https://arxiv.org/abs/2610.35496)
- **When the harness decides success (2610.26632) [abstract]**: on four ARC-AGI-3 games, replaying the model's reasoning recovered the remaining 57% of a 63-point gap when no note-taking was invited; summaries plus notes recovered 86% without replay. Single runs only. — [Harness](https://arxiv.org/abs/2610.26632)
- **AKV [full]**: reasoning drop 36.5 vs 41.0 on SWE-bench, but 56.5 vs 56.0 on BrowseComp-Plus. — [AKV, Table 3](https://arxiv.org/abs/2610.28577)
- Opposite view, ordinary chat: **Do LLMs Benefit From Their Own Words? (2602.24287) [abstract]** finds that quality is largely kept when all earlier assistant turns are replaced by one-sentence summaries, using about 8x less context; old answers can also spread errors. — [Own Words](https://arxiv.org/abs/2602.24287)
- **Reasoning History Compaction (2611.03852) [abstract]**: rewriting earlier thinking into short records usually shortens later thinking; the quality effect depends on the model. — [Compaction](https://arxiv.org/abs/2611.03852)
- Side effect of option B: rows computed while the thinking was visible still carry it. **Sparse Event-KV (2607.23693)** shows that answers follow an omitted observation through later rows; **Aborted but Not Forgotten (2608.15939)** flips a protected effect in 25 of 63 cells through stale KV. — [Event-KV](https://arxiv.org/abs/2607.23693), [Aborted](https://arxiv.org/abs/2608.15939)
- Upstream Strata: a comment on issue #7966 describes a server feature that puts the engine's own tokens (including thinking) back into a matching assistant turn so that the prompt extends the cached one; `preserve_thinking: false` switches it off. User comment read through a saved search result, not checked in the code. — [Strata #7966](https://github.com/Niko1221/Strata/issues/7966)

### Inferences
- **Option C, simplest: `preserve_thinking=true`.** No re-read, vendor default, and the quality evidence for agents favours it. Cost: the window fills faster and more KV must be stored. Because QSA attends to a fixed budget, longer history should slow decoding less than with full attention.
- Then drop thinking rarely and in bulk (e.g. only when the window gets tight), and do that one cut in the background or by hiding rows. This fits the finding that delayed deletion is harmless while immediate deletion is not.
- Ranking for RustingStrata:
  1. keep thinking (exact, free)
  2. hide the rows, gap positions, keep the state (measured on Qwen4 for tool outputs)
  3. as 2, plus replay of the last 5-10%
  4. background re-read (exact, but only helps if the user pauses for minutes: 25,000-95,000 tokens take about 1-10.5 min at 150-450 tokens/s)
- Minimal local test: same recorded tool-loop chats, three variants (keep / hide / cut and re-read); compare task success, loop rate, valid tool-call JSON and top-token agreement of the next answer.

### Gaps
- No Qwen statement found on *why* thinking is preserved. The older Qwen3.5/3.6 cards were not opened.
- No study found on Qwen4 that isolates thinking kept versus thinking dropped.
- Two WebFetch answers covered only parts of long pages (PORTAL, ReSink); tables quoted for them come from index passages or the second page section.
