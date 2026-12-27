# What RustingStrata 1.9.0 already does, where its time goes on 6 GB Turing cards, and what is missing

Method: source and docs of commit 5a9ed4a (= v1.9.0) read, plus the history up to v1.9.1 (27 Dec 2026), releases, issues and PRs. Nothing was built or run.

Tags: **[code]** = read in the source; **[author]** = written by the engine's author or in its docs; **[measured: hardware]** = a reported measurement; **[inference]** = my conclusion, not tested. Line numbers are for the pinned commit.

**Gap list in one table** (details under "Gap list" at the end)

| Area | In the engine, on by default | There, but switched off / half built | Absent |
|---|---|---|---|
| Expert cache | decayed frequency count, saved profile, swaps every 16 tokens | `--chunk dynamic`, `STRATA_PF_ADAPT` | eviction by cost, per-layer quotas, look-ahead from drafts |
| Decode misses | all on the CPU, beside the card's hits | `--host-share` (one expert over PCIe, needs `--arena`), `--tail-skip` | expert prediction + upload before use, CPU/PCIe cost model for writing |
| Drafts | none (`mtp 0`) | MTP 1-4, 6 n-gram kinds, DFlash/DFlash2, separate model | draft length that counts CPU misses, trees for MTP |
| Prompt, GTX 16 | int8 `dp4a` matrix products, attention on plain cores (half FP32, half FP16) | sparse-attention gather, `--prefill-cpu` | chunk-size choice by transfer cost, reordering |
| Prompt, RTX 20 | FP16 tensor cores | int8 `dp4a` with `STRATA_GEMM_FMA=1` | int8 tensor cores (`m8n8k16`) |
| CPU kernels | AVX2, 1-4 tokens at once | K-quant repacking for prompts | repacked/LUT kernel for IQ3_XXS |
| RAM/SSD | Linux page cache + read-ahead | `--arena`, `STRATA_MLOCK_EXPERTS` | own RAM tier with a policy for 16 GB PCs |

## Expert handling

### Takeaway
A frequency cache in VRAM plus CPU execution of every miss. While writing there is no prediction, no upload of a missed expert before use, and no choice between CPU and PCIe; those are the real openings. With 16 GB of RAM the engine also falls into its "model does not fit" mode.

### Cited Findings

**VRAM cache**
- [code] Experts of the same byte size share pools of slots, at most 2 GiB of experts per pool; gate, up and down lie together in one slot — [expert_cache.rs L279-L302](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/expert_cache.rs#L279-L302)
- [code] Size = free VRAM minus the margin (512 MB unless `--vram-margin`), after weights, KV cache and prompt buffer are placed — [gpu_model.rs L1966-L2001](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L1966-L2001)
- [code] Two counts per expert: short (x0.95 per update) and long (x0.999). The long one is saved as a profile and fills the cache at the next start — [expert_cache.rs L11-L12](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/expert_cache.rs#L11-L12), [L364-L396](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/expert_cache.rs#L364-L396)
- [code] Swap rule: a missed expert goes in only if its count is above 1.5 x the coldest resident + 2, and only inside its own pool — [expert_cache.rs L784-L807](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/expert_cache.rs#L784-L807)
- [code] Cadence: every 8 tokens up to 64 swaps per pool; in `serve` every 16 tokens up to 16. It runs between two steps, on the main path — [gpu_model.rs L2097-L2098](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L2097-L2098), [L5983-L5990](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L5983-L5990), [L6122-L6146](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L6122-L6146)
- [author] Going from 16 swaps per 32 tokens to 64 per 8 helped most on fresh prompts (35B Q2_K on CUDA, first prompt 94 to 112 tok/s); with a settled profile no difference — [commit a77f911a](https://github.com/RustingStudio/RustingStrata/commit/a77f911a)
- [code] After a prompt its routing is mixed in: in `serve` capped at 25 % weight and 10 % of the slots, then the reply's own counts come back — [expert_cache.rs L694-L748](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/expert_cache.rs#L694-L748)
- [author] That protection lowered the hit rate of the reply from 83 to 76 % on Qwen3.6 from a cold start, so it is off outside `serve` — [same comment](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/expert_cache.rs#L701-L709)

**Misses while writing**
- [code] The card writes the routing and the activation into pinned host memory and raises a flag; a CPU thread pool spins on it, computes all missed experts and writes one sum back. The card computes its hits meanwhile and waits only at the end of the layer — [cpu_worker.rs L1-L6](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_worker.rs#L1-L6), [L503-L525](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_worker.rs#L503-L525)
- [code] So the split of misses is fixed: 100 % CPU, 0 % PCIe. There is no cost model for writing — [cpu_worker.rs L217-L275](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_worker.rs#L217-L275)
- [code] Exception `--host-share N`: in layers with at least N misses the card reads **one** missed expert over PCIe. Needs `--arena`; default off, noted as slower — [host_share.rs L4-L12](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/host_share.rs#L4-L12), [USAGE.md, Speed](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#speed)
- [code] `--tail-skip R` drops low-ranked experts that are not in VRAM. [measured: GTX 1660 SUPER] R=6: 6 % faster writing, other top token at 5 % of positions (Qwen3.6) — [cpu_worker.rs L31-L63](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_worker.rs#L31-L63), [USAGE.md L227](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#L225-L230)
- [code] The only "prediction" is a hint that pulls the previous token's experts **from VRAM into the L2 cache** (`STRATA_MOE_PREFETCH=1`), not from RAM into VRAM. [measured: V100] it cost 1.9-2.2 % and was rejected — [gpu_model.rs L6003-L6012](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L6003-L6012), [V100-results.md L920-L941](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/V100-results.md#L920-L941)

**RAM, SSD, pinning**
- [code] The model is memory-mapped; misses are read through the page cache. If the file plus 4 GiB fits in free RAM it is read ahead in the background, otherwise not — [weights.rs L575-L590](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/weights.rs#L575-L590)
- [code] If it does not fit: experts that went to the card are dropped from the page cache, and a helper thread asks Linux to read missed experts ahead (`MADV_WILLNEED`) — [weights.rs L1060-L1126](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/weights.rs#L1060-L1126), [cpu_worker.rs L156-L160](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_worker.rs#L156-L160)
- [code] Uploads: one thread copies from the mapping into a 64 MB pinned ring, then DMA. Already pinned memory skips the copy — [cuda/mod.rs L1603-L1630](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/mod.rs#L1603-L1630)
- [code] `--arena` copies the whole file into RAM, if 6 GB stay free, and pins it: direct DMA for prompts — [gguf.rs L1112-L1118](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gguf.rs#L1112-L1118), [host_share.rs L59-L68](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/host_share.rs#L59-L68)
- [code] `STRATA_MLOCK_EXPERTS=1` (missing from USAGE.md) pins only the layers that have experts outside VRAM. GeForce cards refuse read-only mappings, so the pages are copied to private RAM first; only if the model fits — [gpu_model.rs L2002-L2046](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L2002-L2046), [cuda/mod.rs L4203-L4222](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/mod.rs#L4203-L4222)
- [author, measured: 30 GB RAM] A separate pinned RAM tier was tried and **reverted**: copying was faster (334 to 203 ms per 5 GB), but it took RAM from the page cache of models that did not fit; prompt reading fell from 538 to 123-137 tok/s on GigaChat 4 — [commit ee7bcf23](https://github.com/RustingStudio/RustingStrata/commit/ee7bcf23)

**Threads and CPU switches**
- [code] One pool, as many threads as physical cores. `--pin` ties them to cores and leaves the first one for the thread that drives the card — [cpu_worker.rs L143-L155](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_worker.rs#L143-L155)
- [measured: RTX 3060 Laptop 6 GB, i7-12700H] 6 threads 64.5 tok/s, 20 threads 52.6; `--pin` no measurable gain — [issue 222](https://github.com/RustingStudio/RustingStrata/issues/222)
- [author] `--fast-cpu` only matters **without** a card; it is ignored with `--gpu` — [USAGE.md, Model and device](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#model-and-device), [main.rs L1174](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/main.rs#L1174)
- [code] `--prefill-cpu` gives a share of the missed experts of a **prompt** to the CPU, see "Prompt reading".
- [code] IQ3_XXS on AVX2: 8 table look-ups per 32 weights, up to 4 tokens per pass over the weights. The faster 8-row repacked kernels exist only for Q2_K, Q3_K, Q4_K, Q6_K and Q8_0 — [cpu_moe.rs L1106-L1138](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_moe.rs#L1106-L1138), [L2643-L2652](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_moe.rs#L2643-L2652)

### Inferences
- An IQ3_XXS expert is about 1.2 MB (3 matrices of 2048 x 512, 98 bytes per 256 weights), all 10,240 about 12.3 GB, one token's 320 experts about 385 MB. UD files mix types, so real sizes differ.
- Uploading 1.2 MB over PCIe 3.0 x16 at about 12 GB/s takes about 0.1 ms. In issue 222 a missed expert cost the CPU roughly 0.05 ms (5.0 ms per token at 30 % misses, IQ4_XS, DDR5). That fits the finding that a synchronous PCIe share did not pay. Papers that upload misses **on demand** will probably lose here; papers that upload **ahead of time**, during attention or during the draft, address something that is missing.
- `serve` moves at most about one new expert per token and pool, so a topic change needs hundreds of tokens to reach the card.
- 16 GB of RAM: the model part of UD-IQ3_XXS is about 16.5 GB (28 GB minus the 11.5 GB n-gram table), so `fits_ram` is false; `--arena` and `STRATA_MLOCK_EXPERTS` are then refused. A long prompt sweeps layer after layer through more data than the page cache holds, the worst case for a recency-based cache. An explicit policy for which experts stay in RAM is a real gap for this PC.
- The eight magnitudes in the IQ3_XXS table (4, 12, 20, 28, 36, 44, 52, 62; [tables.rs L4](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/quant/tables.rs#L4)) plus a sign fit into 4 bits. An exact repacking to a byte-shuffle kernel, as for K-quants, is therefore possible for about 1.3 x the RAM. Speed gain unknown.

### Gaps
- With 16 GB of RAM only one report was found, on Windows with an IQ4_XS file and `bench`'s repeated paragraph, which touches few experts (53.6 tok/s writing, 714 reading; [issue 656](https://github.com/RustingStudio/RustingStrata/issues/656)). Real prompts and UD-IQ3_XXS on 16 GB are unmeasured.
- The type of each expert tensor in UD-IQ3_XXS was not checked.

## Drafting

### Takeaway
Many draft sources, but the draft length follows acceptance only. The cost of extra CPU experts is in no formula, only in fixed caps. "MTP brings next to nothing on a GTX 1660" is a statement about one setup: another tester measured +16 % on a GTX 1660 SUPER.

### Cited Findings
- [code] Default is no drafts (`mtp 0`) unless calibrated or asked for. If a default applies and experts are partly on the CPU, it is capped at 3, because 8 checked tokens cause about twice the misses — [main.rs L2010-L2017](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/main.rs#L2010-L2017)
- [code] MTP length: over the last 12 steps, with experts on the CPU, the full length is used only if at least 11 had a hit, else 1. `STRATA_MTP_ADAPT_THRESH=hi,mid` softens it. With `--mtp 1` there is nothing to adapt — [gpu_model.rs L731-L760](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L731-L760)
- [code] It pauses for 3 steps after a miss only when acceptance has collapsed (2 or fewer hits in 12) — [gpu_model.rs L793-L802](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L793-L802)
- [code] The gate used by DFlash has a comment naming the missing piece: weigh acceptance against the measured cost of checking — [gpu_model.rs L767-L771](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L767-L771)
- [code] N-gram drafts: `suffix`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`, up to 16 tokens, no cost check. If one matches it replaces the MTP draft for that step; they are not merged — [ngram.rs L1-L45](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/ngram.rs#L1-L45), [gpu_model.rs L5084-L5185](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L5084-L5185)
- [code] DFlash2 blocks of 8 fall to 1 draft after two empty blocks and go back after two hits. It takes MTP's place — [gpu_model.rs L601-L609](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L601-L609), [USAGE.md L409-L416](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#L409-L416)
- [code] What is checked is always one chain. No token tree was found in the sources; DFlash2 only picks one best path among candidates — [gpu_model.rs L392-L470](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L392-L470)
- [code] A check of several tokens reads each missed expert once for all of them — [cpu_worker.rs L236-L262](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_worker.rs#L236-L262)

**Measured**

| Card, model, version | no drafts | `--mtp 1` | 2 | 3 | 4 | Source |
|---|---:|---:|---:|---:|---:|---|
| GTX 1660 SUPER, Qwen4 UD-IQ2_XXS, 1.8.2, 32K window, q8 | 46.8 | **54.1** | 53.6 | 52.0 | 48.5 | [PR 358](https://github.com/RustingStudio/RustingStrata/pull/358) |
| the same after 28K tokens | 45.4 | **48.6** | 47.5 | 45.8 | 44.9 | [PR 358](https://github.com/RustingStudio/RustingStrata/pull/358) |
| RTX 3060 Laptop 6 GB, Qwen4 IQ4_XS, 1.5.1 | **65.5** | 63.5 | 62.6 | 57.5 | 56.1 | [issue 222](https://github.com/RustingStudio/RustingStrata/issues/222) |
| RTX 3060 12 GB, Qwen4 UD-Q5_K_M | 57.2 | **61.1** | 37.1 | | | [BENCHMARKS.md L174-L181](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/BENCHMARKS.md#L174-L181) |
| RTX 2080 Ti 22 GB, Qwen4 IQ3_XXS, all experts on the card, `bench` | 99 | 148 | **159** | 147 | 160 | [issue 251](https://github.com/RustingStudio/RustingStrata/issues/251) |
| GTX 1660, UD-IQ3_XXS, 1.9.0, 256K window, 5.6K prompt | 29.4 | 32.0 (MTP on) | | | | [this project's README, section 1.1](https://github.com/BenediktChlopik/bun-engine/blob/main/README.md) |

- [measured: GTX 1660 SUPER] Up to 1.8.2 a pause rule left 28 % of the Qwen4 steps without a draft although 76 % were accepted. The fix brought 49.6/48.0 to 51.7/53.4 tok/s and is in 1.9.0 — [commit c846d42e](https://github.com/RustingStudio/RustingStrata/commit/c846d42e)
- [code] The MTP head's KV cache always stays in VRAM and is allocated for the whole window, even with `--kv-host all` — [gpu_model.rs L1395-L1404](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L1395-L1404), [USAGE.md L288-L290](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#L288-L290)
- The draft head's layer has experts of its own in the same cache: the log with `--mtp 1` counts 10,496 (41 x 256) instead of 10,240 — [issue 656](https://github.com/RustingStudio/RustingStrata/issues/656)
- [author] The docs still say that drafts pay only when most experts are in VRAM; the 1660 SUPER numbers contradict that, as their tester notes — [USAGE.md L403-L405](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#L403-L405), [PR 358](https://github.com/RustingStudio/RustingStrata/pull/358)

### Inferences
- Why the GTX 1660 at 256K gained little: 256K in q8 takes 2,720 MB for the attention layers ([issue 542](https://github.com/RustingStudio/RustingStrata/issues/542)), about 10 of them, so about 272 MB per layer. With MTP one more such block sits in VRAM, the room of about 235 IQ3_XXS experts. In issue 656, 164 experts more or less moved writing by about 8 %. The tester with +16 % used 32K, where that block is an eighth. **Growing the head's KV cache with the chat, or limiting its window, is a small change no paper is needed for.** Not tested.
- The reported gain (29.4 to 32.0) is from single runs that spread by 28-32, so its size is uncertain.
- Papers on draft length for offloaded MoE (cost = extra misses) fit a gap that the author himself marked. Papers that only offer better drafts help less: with 76 % acceptance the limit is the cost of checking.

### Gaps
- No measurement of DFlash2 for Qwen4 on a GTX 16 or RTX 20 card was found.
- MTP on an RTX 2060 6 GB: nothing found.

## Prompt reading

### Takeaway
The GTX 1660 already has int8 kernels; the RTX 2060 does **not**: it runs FP16 on its tensor cores and leaves int8 unused. At the chunk of 512 that a 256K window needs, copying experts over PCIe is probably the main cost, because every chunk copies most of the model again.

### Cited Findings

**How a chunk runs**
- [code] The prompt goes through each layer `chunk` tokens at a time. (token, expert) pairs are sorted by expert and run as grouped matrix products — [prefill.rs L1-L3](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/prefill.rs#L1-L3), [L1303-L1345](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/prefill.rs#L1303-L1345)
- [code] Every used expert that is not in VRAM is streamed: groups of 16, three rotating buffers, each copy beside the products of the groups before it. After the chunk the copies are gone — [prefill.rs L24-L38](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/prefill.rs#L24-L38), [L1424-L1441](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/prefill.rs#L1424-L1441)
- [code] Copying starts early, during the attention of the same layer (chunks of 128 tokens or more). Starting already in the layer before needs pinned experts, so `--arena` or `STRATA_MLOCK_EXPERTS` — [prefill.rs L889-L935](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/prefill.rs#L889-L935), [L1571-L1579](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/prefill.rs#L1571-L1579)
- [code] `--prefill-cpu`: the experts with the fewest rows go to the CPU. The share starts at 50 % and moves by 2 points per layer towards equal time of CPU and card. This is the engine's only cost model — [prefill.rs L68-L93](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/prefill.rs#L68-L93), [L112-L115](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/prefill.rs#L112-L115)
- [measured: RTX 3060 Laptop 6 GB] with it: chunk 512 618 to 773 tok/s, 1024 894 to 981, 2048 no gain. The second run of each pair may have been warmer — [issue 222](https://github.com/RustingStudio/RustingStrata/issues/222)
- [code] `STRATA_PF_ADAPT=N` moves hot experts into VRAM during a long prompt; off, and marked as untested — [prefill.rs L345-L347](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/prefill.rs#L345-L347)
- [author] `--chunk dynamic` borrows VRAM from the experts for a prompt and gives it back, 256 to 16,384 tokens per chunk; the buffer for the displaced experts may take a quarter of the RAM — [USAGE.md L390-L399](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#L390-L399)
- [code] With `--kv-host all` every chunk copies the whole KV prefix of each attention layer to the card, into a pair of buffers sized for the **full window** that stays allocated — [prefill.rs L1200-L1209](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/prefill.rs#L1200-L1209), [gpu_model.rs L1946-L1957](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L1946-L1957)

**Kernels by card**

| | GTX 1660 (TU116) | RTX 2060 (TU106) |
|---|---|---|
| chosen by | product name | default for sm_75 |
| matrix products | int8, `__dp4a`, IQ2/IQ3 types included | FP16 tensor cores, two `m16n8k8` steps |
| prompt attention | plain cores: query x key in FP32, weights x values in FP16 pairs | FP16 tensor cores |
| int8 tensor cores | none in the chip | not used |
| switch | `STRATA_GEMM_TC=1` / `STRATA_NO_DP4A=1` (slower) | `STRATA_GEMM_FMA=1` gives the GTX 16 path |

- Sources: [cuda/mod.rs L617-L657](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/mod.rs#L617-L657), [L1025-L1039](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/mod.rs#L1025-L1039), [L1209-L1236](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/mod.rs#L1209-L1236), [kernels.cu L1632-L1690](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/kernels.cu#L1632-L1690), [L8591-L8618](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/kernels.cu#L8591-L8618), [L8805-L8840](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/kernels.cu#L8805-L8840), [SUPPORTED_GPUS.md, tiers](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/SUPPORTED_GPUS.md#architecture-tiers-cuda)
- [code] The source says the int8 tensor-core shapes need sm_80. That holds for the `m16n8k16` it uses. NVIDIA documents int8 `m8n8k16` for **sm_75** — [cuda/mod.rs L653-L657](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/mod.rs#L653-L657), [PTX ISA, mma](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
- [code] The FP32 half was chosen on purpose so that large values do not overflow or lose precision — [kernels.cu L8606-L8608](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/kernels.cu#L8606-L8608), [commit e03a9c4b](https://github.com/RustingStudio/RustingStrata/commit/e03a9c4b)
- [code] BF16 weights stay on the FP16/FP32 path on both cards; the comments name Qwen4's hyper-connection matrices (8,192 columns) as such weights. On a GTX 1660 that means plain cores — [cuda/mod.rs L1258-L1261](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/mod.rs#L1258-L1261), [L1438-L1442](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/mod.rs#L1438-L1442)
- [measured: GTX 1650 Max-Q, Qwen3.6 Q4, prompts of 4K/16K/32K] int8 `dp4a` 420/333/255 tok/s, FP16 on plain cores 192/149/115, `m16n8k8` 113/96/95 — [SUPPORTED_GPUS.md L70-L81](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/SUPPORTED_GPUS.md#gtx-1650-max-q-4-gb)
- [author] Qwen4's sparse attention: by default the CUDA prompt path walks key tiles under a mask and skips tiles nobody needs. Reading only the selected cells is opt-in, `STRATA_CUDA_QSA_GATHER=auto` — [USAGE.md L763-L764](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#L763-L764), [commit eba53780](https://github.com/RustingStudio/RustingStrata/commit/eba53780)
- [measured: RX 9070 XT, **Vulkan**] the same idea took a 245K prompt from 562 to 1,629 tok/s; 4K unchanged. Not bit-identical — [commit deb88534](https://github.com/RustingStudio/RustingStrata/commit/deb88534)

**Where the time goes, measured**
- [measured: RTX 3060 Laptop 6 GB, IQ4_XS] 2K prompt by chunk: 512 618, 1024 894, 2048 1,120 tok/s — [issue 222](https://github.com/RustingStudio/RustingStrata/issues/222)
- [measured: GTX 1660 SUPER, 1300 MHz, UD-IQ2_XXS, 28K prompt] chunk 4096 321, chunk 2048 311 tok/s — [USAGE.md L294-L305](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#L294-L305)
- [author] On another MoE the docs name copying missed experts over PCIe as the prompt limit; the roadmap calls the prompt the slowest part on low-end hardware — [BENCHMARKS.md L292-L293](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/BENCHMARKS.md#L292-L293), [ROADMAP.md](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/ROADMAP.md)
- [code] The engine can show it: `STRATA_PF_PROF=1` prints the time per part of each chunk, `STRATA_KPROF` the time per kernel — [pf_prof.rs L1-L10](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/pf_prof.rs#L1-L10), [cuda/mod.rs L930-L933](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/mod.rs#L930-L933)

### Inferences
- Chunk 512 on the GTX 1660: a chunk picks 4,096 experts per layer out of 256, so most are used. At worst nearly 12 GB cross the bus per chunk, 1.0-1.2 s at 10-12 GB/s, a ceiling of about 430-510 tok/s. The user's 343-366 tok/s are 1.4-1.5 s per chunk. So copying may be more than half of the time. At chunk 2048 and above the 1660 SUPER looks limited by computing instead (311 against 321).
- Hence **bigger chunks come before new papers**: `--chunk 1024`, `2048` or `dynamic` with `--kv-host all`. Price: prompt buffer 364 MB at 1024 ([issue 542](https://github.com/RustingStudio/RustingStrata/issues/542)), 611 MB at 2048 and 1,141 MB at 4096 ([USAGE.md L306](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#L306)).
- Near a full window the KV copies add up: about 10 layers x 272 MB = 2.7 GB per chunk, 0.2 s per 512 tokens.
- RTX 2060: the untested `STRATA_GEMM_FMA=1` shows in minutes if int8 on plain cores beats FP16 tensor cores there; it also moves attention off the tensor cores. A true int8 `m8n8k16` kernel with FP16 tensor-core attention does not exist in the engine.
- Papers on token/expert reordering, larger virtual batches for prompts or skipping rare experts in a chunk target the copying and would be new here. FlashAttention-style tiling and overlap of copying and computing are already there.

### Gaps
- No RTX 2060 profile, and no chunk sweep with UD-IQ3_XXS on a GTX 1660.
- No CUDA figure for the sparse-attention gather was found.

## Reported speeds on 6 GB and similar cards

### Takeaway
The docs have GTX 1660 SUPER and GTX 1650 rows and **no RTX 2060 6 GB row**; the nearest Turing card with tensor cores is a 22 GB RTX 2080 Ti. More experts in VRAM is the lever with the clearest measured effect.

### Cited Findings

| Card, PC | Model, version | Settings | Experts on card | Writes | Reads | Source |
|---|---|---|---:|---:|---:|---|
| GTX 1660, Ryzen 5 **2600**, 31 GiB, SATA SSD | UD-IQ3_XXS, 1.9.0 | 256K, `--kv q8 --kv-host all --chunk 512` | ? | 28-32 | 343-366 (22.5K) | [project README 1.1](https://github.com/BenediktChlopik/bun-engine/blob/main/README.md) |
| GTX 1660 SUPER at 1300 MHz, 5700X, 32 GB | UD-IQ2_XXS | 256K q4, KV in VRAM | 333 | 37.6 | 315 | [USAGE.md L294-L305](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#L294-L305) |
| same | same | KV in RAM | 1,825 | 42.7 | 321 | same |
| same | same | KV in RAM, chunk 2048 | 2,453 | 44.3 | 311 | same |
| same card and PC, clock not stated | UD-IQ2_XXS | 64K q8, chunk 2048, `--mtp 1` | ? | 60.5 | 424 (28K) | [USAGE.md L740-L748](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#L740-L748) |
| GTX 1660 SUPER, i5-10400, **16 GB**, Windows | IQ4_XS (31.5 GB file), 1.9.0 | 16K f16, chunk 4096, `--mtp 1` | 483 | 53.6 | 714 | [issue 656](https://github.com/RustingStudio/RustingStrata/issues/656) |
| GTX 1660 SUPER at 1200 MHz | Qwen3.6 UD-Q2_K_XL, older version | 32K | 2,494 | 50.0 | 214 (4K) | [SUPPORTED_GPUS.md](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/SUPPORTED_GPUS.md#gtx-1660-super-6-gb) |
| GTX 1650, Ryzen 4600H, 64 GB | UD-IQ4_XS, after the Zen fix | 256K q8 in RAM, chunk 1024 | 130 | 28.2 | 322 (4K) | [issue 542](https://github.com/RustingStudio/RustingStrata/issues/542) |
| RTX 3060 Laptop 6 GB, 32 GB | UD-IQ4_XS, 1.5.1 | 128K q4, chunk 1024, `--prefill-cpu` | 910 | 62.2 | 926 (4K) | [issue 222](https://github.com/RustingStudio/RustingStrata/issues/222) |
| RTX 2080 Ti 22 GB | GSQ-RCO IQ3_XXS, 1.6.0 | 256K-512K q8, `--mtp 2` | (nearly) all | 159 (`bench`, 256K), 113-116 (`serve`, 512K) | about 1,460 | [issue 251](https://github.com/RustingStudio/RustingStrata/issues/251) |

- `bench` repeats one paragraph, which touches few experts: in issue 656 all 320 of 320 drafts were accepted. The author calls it an upper bound — [issue 656](https://github.com/RustingStudio/RustingStrata/issues/656), [issue 251](https://github.com/RustingStudio/RustingStrata/issues/251)
- [measured: GTX 1660 SUPER] margin sweep on 1.9.1: 442 experts 50.1 tok/s (hit rate 52.8 %), 483 50.9 (55.4 %), 524 52.7 (57.8 %), 606 **54.1** (61.3 %, `--vram-margin 256`) — [issue 656](https://github.com/RustingStudio/RustingStrata/issues/656)
- [measured: GTX 1650, 23 % hit rate] one slow CPU instruction on Zen 2 cost a third of the writing speed (28 to 20 tok/s) — [issue 542](https://github.com/RustingStudio/RustingStrata/issues/542)
- [measured: RTX 2080 Ti] a q4 KV cache was slower than q8 with all experts on the card (42.5 against 55.6) — [issue 251](https://github.com/RustingStudio/RustingStrata/issues/251)

### Inferences
- From the margin sweep: 8.5 points of hit rate saved about 3 ms of a 40 ms step (2 tokens with a draft). Extended in a straight line, a hit rate of 100 % would give about 1.7 x. So misses are roughly 40 % of the time on that PC and the card's own work the rest. Rough: one card, a synthetic prompt.
- The user's 28-32 tok/s come from a Ryzen 5 2600 (Zen+, half-width AVX2) with a SATA SSD. The Ryzen 7 5800X should compute misses clearly faster, so **the baseline on the target PC is unknown and probably higher**. Measure it before judging a paper by that number.

### Gaps
- No published row for an RTX 2060 6 GB. Resident experts and hit rate of the user's GTX 1660 runs are not recorded; the engine prints both.

## After 1.9.0, and the licence

### Takeaway
One release followed, 1.9.1 (27 Dec 2026). For these cards it brings one likely gain (faster uploads) and one measured loss (-4.4 % writing), which `--vram-margin 256` more than recovers. Code may be ported in or out only with the engine's licence attached.

### Cited Findings
- [measured: GTX 1660 SUPER, 10 runs each] 1.9.1 places 442 instead of 483 experts and writes 51.2 instead of 53.6 tok/s; reading unchanged — [issue 656](https://github.com/RustingStudio/RustingStrata/issues/656)
- [code] Uploads of 256 KiB or more are copied into the pinned ring by up to 4 threads instead of 1. Reason given: one thread is much slower than the bus — [commit 85ba5282](https://github.com/RustingStudio/RustingStrata/commit/85ba5282)
- [author] Zen 1/Zen 2 fix for IQ4_XS. The 5800X is Zen 3 and not affected — [commit d3e31754](https://github.com/RustingStudio/RustingStrata/commit/d3e31754), [issue 542](https://github.com/RustingStudio/RustingStrata/issues/542)
- [author] Also: KV growth that fails keeps the old cache, chats with the same system prompt keep their own cache; a new GPU memory budget module — [releases](https://github.com/RustingStudio/RustingStrata/releases)
- 1.8.9 did not compile its kernels on GTX 16 / RTX 20 cards; fixed in 1.9.0 — [issue 636](https://github.com/RustingStudio/RustingStrata/issues/636), [releases](https://github.com/RustingStudio/RustingStrata/releases)
- Licence, [RustingStrata License 1.0](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/LICENSE.md) (unchanged in 1.9.1): use, change and distribute allowed; no selling of the engine itself; copies or substantial portions must carry the licence, name Vasyl Trefilov, describe changes and **stay under the same licence**; programs that only use it must state "Uses RustingStrata by Vasyl Trefilov"; third-party parts keep their own terms.

### Inferences
- The upload commit is small (one new file, one changed call) and is the first candidate to backport to the held 1.9.0. It should matter most at chunk 512. In issue 656 reading did not change, but at chunk 4096, where computing dominates.
- Engine code cannot be moved into the MIT-licensed part of this project; it has to stay in the patch folder under its own licence, as today. Ideas can be rebuilt freely: the author does the same with PolyStrata and says so in comments ([cpu_worker.rs L368-L370](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_worker.rs#L368-L370)). Not legal advice.

### Gaps
- No measurement of 1.9.1 against 1.9.0 with UD-IQ3_XXS or at chunk 512.

## Open ideas of the author and contributors

### Takeaway
Reading prompts on small cards is on the roadmap; streaming, polling and KV offload are open. No open item covers expert prediction or a cost-aware draft length.

### Cited Findings
- Roadmap: faster prompt reading on a small card with the experts in RAM; faster cold start when the model is larger than VRAM and RAM — [ROADMAP.md](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/ROADMAP.md)
- [author] After a contributor's list of experiments the author wanted to test: updates every token with 32 swaps, a **router look-ahead on the card**, an English draft vocabulary. The last one is in 1.9.0; no trace of the look-ahead was found in the sources — [issue 51](https://github.com/RustingStudio/RustingStrata/issues/51), [gpu_model.rs L655-L707](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L655-L707)
- [PR 472](https://github.com/RustingStudio/RustingStrata/pull/472) (open): stream common layer weights to free VRAM. [measured: GTX 1050 2 GB] asynchronous against synchronous streaming 1.7-2.6 x; far slower than keeping the layers on the card — [issue 470](https://github.com/RustingStudio/RustingStrata/issues/470)
- [PR 603](https://github.com/RustingStudio/RustingStrata/pull/603) (open): less spinning of the CPU threads. The author asks for numbers with frequent misses first.
- [Issue 221](https://github.com/RustingStudio/RustingStrata/issues/221) (open): move parts of a live KV cache in and out; "can't promise it soon".

### Gaps
- Forks were not searched; the discussions page showed only one thread.

## Gap list for judging papers

### Takeaway
Most promising: look-ahead upload of experts, draft length that counts misses, an own RAM policy for 16 GB, an int8 tensor-core kernel for the RTX 2060 and a better IQ3_XXS CPU kernel. Settings and two small code changes come first because they cost almost nothing.

### Cited Findings
The evidence is in the sections above; this list only sorts it.

### Inferences

**Before any paper (settings or a few lines)**
1. `--chunk 1024 / 2048 / dynamic` instead of 512, with `--kv-host all`.
2. `--vram-margin 256`; monitor on another output.
3. `STRATA_CUDA_QSA_GATHER=auto` for long prompts (on Vulkan it paid from 16K on; answers can differ slightly; no CUDA number exists).
4. `--mtp 1`, measured with a 32K window as well as with 256K.
5. RTX 2060: `STRATA_GEMM_FMA=1` against the default.
6. Multi-threaded upload from 1.9.1.
7. KV buffers of the draft head and of the prompt stage sized by the chat, not by the window: up to 272 MB each at 256K q8.

**Worth a paper**

| # | Gap | State in the engine | Helps | What a paper must show |
|---|---|---|---|---|
| A | Predict the next layers' experts and upload them early | absent | writing | hit rate gain at 5-20 % of experts in VRAM, over a busy PCIe 3.0 link |
| B | Draft length and choice by cost of extra misses | absent, marked in a comment | writing | gain with CPU experts at 60-75 % acceptance |
| C | Use the draft tokens to fetch experts before the check | absent | writing | works with 1-3 drafts |
| D | Split of misses between CPU and PCIe while writing | one expert per layer, off, slower | writing | asynchronous, not on demand |
| E | RAM tier with its own policy on 16 GB | page cache only; pinned tier reverted | both | gain when the model does **not** fit in RAM |
| F | Less copying per prompt chunk (order, grouping, rare experts) | large chunks, CPU share | reading | same answers |
| G | int8 tensor cores on sm_75 | absent | reading, 2060 | a Turing kernel, not Ampere |
| G2 | Cheaper hyper-connection and attention math without tensor cores | FP32/FP16 on plain cores | reading, 1660 | same answers, or a stated loss |
| H | Table/repacked CPU kernels for IQ3_XXS | only K-quants | writing | AVX2 without VNNI |
| I | Cache policy (cost, layer, recency) | decayed frequency | writing | better than frequency with hysteresis |
| J | Both cards: spare card computes missed experts | layer split only, cards take turns ([USAGE.md, Several GPUs](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/docs/USAGE.md#several-gpus)) | both | - |

**Little to expect**
- Better drafts alone (acceptance is already 58-76 %), smaller KV formats (KV is already in RAM; q4 was slower on Turing), overlap of copying and computing (exists), a pinned RAM tier when RAM is short (tried), L2 prefetch (tried, slower).
- Skipping experts exists as `--tail-skip`; a paper must beat 6 % speed for 5 % changed top tokens.
- Speedups in papers against llama.cpp or on-demand loading do not carry over: this engine already has an expert cache, CPU execution of misses and overlapped streaming.

### Gaps
- No time split per phase exists for the GTX 1660 or RTX 2060. One run with `STRATA_PF_PROF=1` (reading) and the printed hit rate and worker time (writing) would decide between F/G and A-E.
