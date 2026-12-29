# Writing (decode) speed of RustingStrata: what the source code still leaves open

Read on 29 December 2026 in the patched source `third_party/rustingstrata` (RustingStrata 1.9.1 with our 48 patches). Read only: nothing was compiled, run or measured by me.
Paths without a folder are in `third_party/rustingstrata/src/`. Marks: **[code]** read in the source, with line; **[measured: who]**; **[inference]** mine, untested; **[estimate]** a calculated number, with its derivation.

Left out because it is patched, tried or rejected already (`RUSTING_PATCHES.md`, README "bottlenecks" and "hardware-load", the German report): row prefetch and faster IQ3 unpacking (12), late swaps (11), Expert Tiering (05), window cache (09), fused hyper-connection kernels (30), SpecFit with 4 drafts (01/08), 2nd draft only when sure (40), tail-skip/CoPrune/route-near, `--host-share`, `--arena`, L2 prefetch of the next layer, experts of the next layer over PCIe, read-ahead into the CPU's L3 (Strata: 21.5 instead of about 31 tok/s on the tester's Ryzen 5 2600), thread counts 7/16, `--pin`, huge pages, `STRATA_CUDA_WAIT`.

## Ranked list: which new changes are worth building?

### Takeaway
No single hidden brake was found; the hand-over between card and CPU is already asynchronous. The best new points are (1) checking even the *first* draft only when the draft head is sure, which can be tried today with switches, (2) dividing the card's room among layers by what an expert costs the CPU, and (3) repairing the bookkeeping that decides which experts are on the card. For the 15.5 GB "abliterated" file there is one more large one (4).

### Cited Findings

All gains are **[estimate]** for writing with one chat, not additive, and smaller than the 6 to 8 % noise of the tester's laptop. "Same" = same answers up to the CPU/card rounding that the engine has anyway.

| # | Change | Where | Gain (estimate) | Answers | Effort / risk |
|---|---|---|---|---|---|
| 1 | Check the first draft only if it is likely enough | `gpu_model.rs` l. 6821-6843 | +3 to +5 % over `--mtp 1` | same | **zero code to try:** `--mtp 1 --set STRATA_SPECFIT=1`; low |
| 2 | Room on the card per layer group by CPU cost, not equal shares | `expert_cache.rs` l. 318-347, 368 | CPU part -1 to -7 %, so 0 to +2 % (more on the Ryzen 5 2600, about 0 on a memory-bound CPU) | same | about 40 lines; low |
| 3 | Bookkeeping of the expert statistics: memory in tokens instead of in swaps, right cap after a prompt, counts per chat | `expert_cache.rs` l. 353, 1005-1023, 1073-1079 | +1 to +4 %, more when chats alternate | same | about 60 lines; medium (can also lose) |
| 4 | Only files with BF16 hyper-connections (GSQ-RCO, "abliterated"): turn them into Q8_0 while loading | `gpu_model.rs` load, `cuda/mod.rs` l. 2321, 3095-3097 | about +5 to +9 % on a GTX 1660 | **change slightly** (as in the UD file) | about 80 lines; low |
| 5 | Read the RAM copy of an expert that leaves the card from the SSD at once | `expert_cache.rs` l. 1131-1146 | only 16 GB PCs: up to 2.5 ms saved each time, how often is unknown | same | about 10 lines; low |
| 6 | IQ3 experts that stay on the CPU in an exact 4-bit form | `cpu_moe/iq3.rs`, `cpu_moe.rs` l. 5154 ff. | Ryzen 5 2600: about +5 %; laptop: about 0, possibly a loss | same bits possible | 300+ lines, costs RAM; medium to high |
| 7 | Row prefetch missing while drafts are checked; IQ4_XS scales unpacked one by one on Zen/Zen 2 | `cpu_moe.rs` l. 5731-5765, 5846-5890, 1184-1206 | about +1 % | same bits | 10 to 20 lines; very low |
| 8 | Draft probability computed on the card | `gpu_model.rs` l. 6752-6758 | +1 to +2 %, only with SpecFit / `--draft-min-p` | same | one small kernel; low |
| 9 | One parallel region per layer instead of two, smaller pieces when few experts miss | `cpu_worker.rs` l. 678-694, `cpu_moe.rs` l. 5090-5093, 5181 | +1 to +2 % | same bits | 100 lines; medium |
| 10 | n-gram rows of the sure token read while the draft is made | `gpu_model.rs` l. 4201-4240, `model.rs` l. 1095 | 0 with warm rows, up to 1 to 4 % with a cold SATA SSD | same | 30 lines; low |
| 11 | Scratch for 17 rows although one draft needs 2; router in F32 | `cpu_worker.rs` l. 32, `gpu_model.rs` l. 1880-1884, 2274 | about 35 to 80 MB = 25 to 60 experts, below +1 % | scratch: same; router: tiny change | medium; low value |

**1. First draft only if likely.**
- [code] The patch-40 rule never questions the first draft: `if min_p > 0.0 && i + 1 < k_eff && self.draft_share()? < min_p { break; }` — `gpu_model.rs` l. 6827; its description says "the first draft of a step always" — `specfit.rs` l. 71-72.
- [code] With the start's default `--mtp 1` the draft is always checked, unless the last 12 steps went very badly (`adapt_skip`) — `gpu_model.rs` l. 6776-6790, 6866-6872.
- [code] SpecFit can choose zero drafts: `chain_cut` loops `for n in 0..=p.len()` and `toks.truncate(keep + 1)` then checks the sure token alone — `specfit.rs` l. 82-101, `gpu_model.rs` l. 6840-6843. It measures the time of both kinds of step itself and tries the other length every 8th step (l. 123-131).
- [code] The combination is untested: `rusting.py` gives `--specfit` four drafts (l. 792) and the tuner tries only `{"--specfit": True, "--mtp": 4}` — `scripts/launchers/rusting_tune.py` l. 997. SpecFit with 4 drafts was the fastest exact try on the laptop: 43.0 against 36.0 tok/s [measured: gredo11dev, one start, noise 6 to 8 %] — README 1.1b.
- Change: today `rusting run --mtp 1 --set STRATA_SPECFIT=1`; in code let `STRATA_DRAFT_MIN_P` also apply to i = 0 with its own threshold, and add the pair to the tuner.
- [estimate] On the GTX 1660 one draft gave +9 % (29.4 → 32.0, single runs, issue 23). If 2 of 3 drafts are right, a step with a draft then costs 1.667/1.09 = 1.53 plain steps. Assumed: 65 % of the drafts are 85 % sure, 35 % are 33 % sure, making a draft costs 0.05. Checking only the sure ones gives 1.140 instead of 1.090, so +4.6 % (3.0 % if a step with a draft costs 1.45, 5.8 % if 1.6). The spread of the head's certainty is an assumption.
- Without a card: the stand-in with `--echo` (drafts that are often right) checks that the words stay the same; the speed needs a card.

**2. Room by cost.**
- [code] Pools hold experts of one size and at most 2 GiB of *all* their experts, not of those that fit: `const MAX_POOL_FULL_BYTES: usize = 2048 << 20;` … `sb == off && (cnt + n) * off <= MAX_POOL_FULL_BYTES` — `expert_cache.rs` l. 318, 331. Each pool then gets the same share: `let frac = (budget as f64 / total.max(1) as f64).min(1.0);` and `pool_slots(frac, k, 1)` — l. 340, 368; `pool_slots` is `(frac * k) as usize` — `gpu_arena/contiguous.rs` l. 12. Filling and swapping stay inside a pool (l. 412, 1125-1134), so a hot layer can never get room from a cold one.
- The real UD-IQ3_XXS has three kinds of layers (header read on 24 December): 0-23 gate/up IQ3_XXS, down IQ3_S; 24-31 IQ4_XS and Q4_K; 32-39 IQ3_S and IQ4_XS — `docs/bantam.md` l. 36-42. Calculated: 1.195 / 1.625 / 1.391 MiB an expert, 13.2 GiB in all, which matches the 13.2 GiB in the tester's log.
- [estimate] That makes nine pools (6, 6, 6, 6 / 4, 4 / 5, 3 layers and the draft layer), each with 15.7 % of its experts at 2,291 MB.
- [inference] An expert of layers 0-23 is the smallest on the card but the slowest for an AVX2 CPU, because its codebook is looked up one by one. Counting micro-operations in the kernels gives about 53 : 23 : 42 per 32 weights for the three kinds (`cpu_moe/iq3.rs` l. 188-227, `cpu_moe.rs` l. 1184-1356), so per MB of the card about 3 : 1 : 2.
- Change: (a) let the 2 GiB rule count the slots that are really allocated, one pool per size; (b) weight the shares with a measured time per layer kind. The CPU worker already takes the time of each request (`t0.elapsed()`, `cpu_worker.rs`, end of the loop); keep it per layer instead of one sum. (c) Use count × time in `fill` and `swap`.
- [estimate] With the project's own coverage curve while writing (10 % of the experts cover 52 %, 20 % cover 73 %, 30 % cover 84 %; other file, `reports/m2b-expert-hotness.md`), shares of 21 / 7 / 14 % instead of 16 % everywhere cut the CPU's work by 7 % if the CPU is limited by computing, 1 % halfway, 0 if it is limited by RAM speed. At a quarter to a third of a token's time that is 0 to about 2 % tok/s. Merging pools adds little: all layers together beat equal shares by 0.6 to 0.9 points of hits at 55 % (same report).
- Without a card: `examples/cpu_expert_bench.rs` and `dotn_bench.rs` give the time per type on the real CPU; the shares can be replayed on recorded routing.

**3. Statistics.** Four separate points, all [code]:
- *The memory is counted in swaps, not tokens.* `for c in &mut self.counts { *c *= KEEP; }` runs once per `adapt` (l. 1073-1077, `KEEP` 0.95), `adapt` runs every 8 tokens, in `serve` every 16 (`gpu_model.rs` l. 7911). So `STRATA_ADAPT_EVERY=4` swaps four times as often **and** forgets four times as fast (about 80 instead of 320 tokens). The +3 % measured for it by others on a GTX 1660 SUPER mixes both, and the tuner's try "change places half as often" also doubles the memory. Change: `KEEP.powf(every / 8.0)`, plus a switch for the memory alone.
- *The start assumes 8 tokens:* `let steady = (m.n_used() * 8) as f32 / (1.0 - KEEP);` (l. 353), half the true size in `serve`. The gentle blend of a prompt is therefore about 12 %, not the 25 % in the comment.
- *The cap after a prompt comes from the smallest pool:* `let min_pool = self.pools.iter().map(|p| p.owner.len()).filter(|&l| l > 0).min()` … `(min_pool / 10).max(1)` (l. 1013-1014) for every pool. `docs/USAGE.md` l. 808 says "at most 10% of the expert slots". If the draft layer has a size of its own (assumed: Q4_K), the smallest pool has about 40 slots, so 4 swaps a pool, about 36 in all or 2 % of the slots.
- *What a prompt placed tends to be taken back:* `let kept = keep_decode.then(|| self.counts.clone());` … `if let Some(k) = kept { self.counts = k; }` (l. 1010, 1019). After the swaps the old counts return, by which the newcomers are the coldest, so the next `adapt` can exchange them again. This also holds with `STRATA_PREFILL_PROTECT=0`, so the tuner's try of that switch cannot show what it could give.
- Change: keep the counts per chat (10,496 numbers, 42 KB) in `Seq` and `Parked` and bring them back with the chat; for a *new* chat keep a part of the prompt's counts; cap = 10 % of each pool's own slots.
- Evidence that placement matters: hot experts of prose cover 97 % of prose but 66 % of code with 55 % on the card (`reports/m2b-expert-hotness.md`). The engine's comment (l. 1003-1004): the gentle rule lowered hits from 83 to 76 % after a cold start with a long prompt. **Against it:** in NInfer-all prompts that move experts cost 4 to 7 % with eight chats in turn (`05-output-speed.md`, row 36). So test per-chat counts first, the prompt rule second. NInfer-all also got 18 to 29 % fewer misses, but only 4 to 5 % speed, by dividing counts by the time since the last use (row 32).
- Without a card: record the routing of a few real chats on a CPU run, replay the rules offline and compare misses. This is the cheapest safe test in the list.

**4. BF16 hyper-connections in GSQ-RCO files.**
- GSQ-RCO files hold these matrices as BF16, Unsloth's UD files as Q8_0 — `research_notes/rustingstrata_three_cards/04-input-speed.md` l. 19. From the shapes (`tests/checks/make_synthetic_model.py`): 41 layers × 2 × (256 × 8,192 + 8,192 × 260) values = 693 MB in BF16, 368 MB in Q8_0, all read for every token.
- [code] Patch 30's joined kernels refuse BF16: `if !self.hc_fuse || up.ty != GgmlType::Q8_0 …{ return Ok(false); }` (`cuda/mod.rs` l. 3097), `!Self::float_ty(a.ty)` (l. 2322).
- [estimate] 325 MB less to read at the GTX 1660's 192 GB/s is 1.7 ms of about 31 ms (5 %); the room holds about 270 more experts of that file (+16 %, about 4 points more hits, 1 ms). RTX 2060 (336 GB/s): about half of the first part. Patch 30 starts to work on top.
- It matters because README names this 15.5 GB file as the thing to try with 16 GB of RAM. It does nothing for UD-IQ3_XXS. The type should be read from the downloaded header first; if the file already has Q8_0, drop this point.

**5. Experts that leave the card.**
- [code] At the load the hottest two thirds of the placed experts are thrown out of the file cache on purpose (`Pages::Drop`, `expert_cache.rs` l. 423-429; `MADV_PAGEOUT`, `weights.rs` l. 1133-1137). When `swap` later moves such an expert off the card it only clears the table entry (`table[oe] = -1`, l. 1136) and asks for nothing. The SSD is asked when a token misses it (`cpu_worker.rs`, `pre.send(rs)`), while the card waits.
- Change: in `swap`, hand the leaving expert's three ranges to a `Prefetch` thread; optionally do not swap out an expert whose copy is not in RAM (`weights::cached`) for a small gain.
- [estimate] 1.25 MB at 0.5 GB/s (the server's SATA SSD) is 2.5 ms, against about 31 ms for a token; NVMe about 0.4 ms. How often it happens is unknown. `STRATA_NO_PAGEOUT` avoids it only by keeping useless copies in RAM.
- Without a card: the stand-in with a file that "does not fit" (`STRATA_PRELOAD=0`) and `mincore` counts.

**6. IQ3 as exact 4 bits.** The idea is in `engine_gaps.md` l. 63 ("Speed gain unknown"); new here is the bound.
- [code] One token reads eight codebook entries per 32 weights one by one: `let g = |k: usize| *IQ3XXS_GRID.get_unchecked(*q.add(k) as usize) as i32;` and `_mm256_set_epi32(g(7), … g(0))` — `cpu_moe/iq3.rs` l. 199-201. Table values are only 4, 12, 20, 28, 36, 44, 52, 62 (`quant/tables.rs` l. 4), so magnitude and sign fit in 4 bits.
- [estimate] A byte shuffle needs about 18 instead of 53 micro-operations per 32 weights. On a Ryzen 5 2600 (256-bit work split in two) the IQ3 kernels then come to about 80 µs an expert on six cores at 3 operations a clock and 3.6 GHz; the 4-bit form would hit the RAM limit instead (1.6 MB at about 30 GB/s, 55 µs). A third less for two thirds of the CPU's work, so roughly 20 % of 25 to 30 % of a token: about +5 %. A CPU that is already limited by RAM reads 1.33 times as much and can lose.
- Costs: about 1.6 MB of non-reclaimable RAM an expert. For 1,500 experts 2.4 GB, minus the file copies that can go. On 16 GB this fights bottleneck no. 1, so only with a fixed small budget or on a PC with more RAM. Item 2 attacks the same cost without RAM and should come first.

**7. Small gaps in the CPU kernels.**
- [code] With one token all paths ask for rows ahead (`iq3::ahead`, `cpu_moe.rs` l. 5247, 5265, 5335, 5349). In the path for checking drafts (two or more tokens, i.e. nearly every step with `--mtp 1`) these lines are missing for IQ4_XS experts shared by 2 to 4 tokens (l. 5731-5765) and for **every** Q4_K `down` matrix (l. 5846-5890). Both occur in layers 24-31. Patch 12 therefore does not reach them.
- [code] On Zen and Zen 2 (the Ryzen 5 2600) the eight scales of an IQ4_XS block are taken apart in a scalar loop (`for ib in 0..8 { tmp[ib] = … }`, l. 1195-1198), because PDEP is slow there. Variable shifts (`_mm256_srlv_epi32`) give the same values. The compiler may already do this; look at the machine code first.
- [estimate] About 12 % of the CPU's bytes in a draft step come without the prefetch; 20 % faster there is 2 to 3 % of the CPU time, so below 1 %. The scales: about 60 of 220 micro-operations of a block, for about a quarter of the CPU work, on the 2600 only.
- Without a card: `cargo test` compares bits, `examples/moe_cpu_layer_bench.rs` measures a token's expert work on the real file.

**8. Draft probability.**
- [code] `top_share(&t.gpu.get::<f32>(&t.logits, 0, n)?)` copies every score of the draft head to the CPU and adds them up on one thread — `gpu_model.rs` l. 6757, `specfit.rs` l. 63-67. `n` is the short word list, up to 4/5 of 248,320 words (`build_shortlist`, l. 931), so up to 0.8 MB for each draft while the card waits.
- [estimate] 0.3 to 0.4 ms a draft; with 2 to 3 drafts in a step of 45 to 50 ms about 2 %. A kernel beside `argmax_rows` that also returns the sum of exponentials needs microseconds. It makes item 1 cheaper too.

**9. Threads.** See the next section.

**10. n-gram rows.**
- [code] `put_embed` reads the 16 rows of each token before the forward starts (`ple_batch`, `gpu_model.rs` l. 4225-4238). A single token reads them one after the other: `if let [t] = tokens { return self.ple_embed(prev, *t); }` — `model.rs` l. 1095; only two or more tokens use several threads. The token that is sure is known before the draft head runs, but its rows are read after it.
- Change: read them on another thread while the draft head runs. The rows are first used in layer 1 (`ple.layers [1]`), so a wait inside the graph as in `moe_combine` would even hide them behind layer 0.
- [estimate] 16 single reads of about 0.1 ms on a SATA SSD are 1.6 ms (5 %), if none is cached. The engine's manual names 2 to 3 % for rows read from the drive. Patch 11 (`STRATA_PLE_WILLNEED=1`) already removes most of it.

**11. Room.** See the section on the card's room.

### Inferences
- Suggested order: 1 (switches only) → 7 and 5 (tiny) → replay tool for 3 → 2 → 8. Item 4 only if the GSQ file is used. Item 6 last.
- A ceiling for everything on the CPU side: notes row 30 fits about 30 µs per missed expert on a GTX 1660 SUPER with a Ryzen 7 5700X, so no miss at all would bring only about 13 % there. On the Ryzen 5 2600 I estimate 60 to 80 µs (about 110 misses, 7 to 9 ms of about 31 ms).
- The rest is mostly the card. The weights every token reads, about 1.8 GB in UD-IQ3_XXS, take at least 9 ms at 192 GB/s. That is why drafts, which read them once for two tokens, are the stronger lever on a GTX 1660.

### Gaps
- No profile of one decode step exists for these PCs. `STRATA_VK_PROF=1` prints four host times a step on every backend, `STRATA_KPROF` the kernels, `GET /api/stats` `cpu_secs` (patch 41). Without them the shares above stay estimates.
- The types of the draft layer's experts and of the output matrix in the real UD file were not checked (generator: Q4_K and Q6_K).

## One decode step: which waits, round trips and copies are there, and how do the threads wait?

### Takeaway
A plain step has one launch and one wait on the host; the 40 hand-overs to the CPU run inside the recorded graph. What is left is the turn-taking itself, about 1 ms of flags and wake-ups per token (estimate), and uneven ends of the CPU's work.

### Cited Findings
- [code] The whole forward is one recorded CUDA graph, `self.gpu.graph(key, &mut || self.forward(nt, gq, None))` — `gpu_model.rs` l. 5849-5856. The host puts two small buffers and the embeddings, launches, and waits once for 32 candidates (`topk_rows`) or the argmax. With drafts there is one more launch and wait per draft (`mtp_run_inner`, l. 7180).
- [code] In a layer the router's kernel writes ids, weights and the 8 KB activation into pinned RAM and raises a flag after `__threadfence_system()`; a layer without a miss raises only a skip flag "without the ~4 us system fence" — `cuda/kernels.cu` l. 8029-8076. The card then computes the shared expert and its own experts, and only `moe_combine` waits: `while (mb[16] != seq) strata_nanosleep(100)` (l. 8296-8304). So card and CPU overlap already.
- [code] The next layer cannot start earlier: `hc_read` mixes all four streams that `moe_combine` has just changed.
- [code] CPU side per layer: `wait_req_hot` is one `rayon::broadcast` in which one thread watches the flag and the others spin up to 2 ms (`cpu_worker.rs` l. 678-694); then the worker thread alone copies the mailbox and rounds the input (`cpu_moe.rs` l. 5172); then `on_pool` is a second broadcast, which "waits until every pool thread has run it" (l. 5086-5093).
- [code] Threads are the physical cores (`main.rs` l. 874, 1608), not tied to cores unless `--pin`. The thread that drives the card spins too (`WaitPolicy::Spin`, `cuda/mod.rs` l. 1577-1587), so on a 6-core CPU seven threads are awake and one shares a core. The tuner tries the alternatives already.
- [code] Pieces are fixed: `let (gu_rows, down_rows) = (64usize, 128usize);` (`cpu_moe.rs` l. 5181), 16 + 16 pieces an expert. `down` of an expert starts only when its last gate/up piece is done.
- [code] The draft head has a CPU worker and thread pool of its own (`h.worker`, l. 7170), which sleeps between drafts.
- [code] After the wait the host counts the routing and, every 16 tokens, swaps experts before the next launch (`after_experts`, l. 8048-8074); patch 11 moves the copies beside the next step.

### Inferences
- Item 9a: the waiting threads could start computing directly. The thread that sees the flag prepares the input and publishes a counter, the others spin on that counter; one parallel region per layer or per token. [estimate] about 5 µs × 40 layers = 0.2 ms, 0.6 %. The engine's own step from sleeping to spinning threads saved 1.3 ms of 10.4 [measured: author, RTX 3060, 6 threads, other model], which is already in.
- Item 9b: with one missed expert, 16 pieces on 6 threads need 3 rounds where 2.67 would do, twice. Pieces of 32 and 64 rows when three or fewer experts miss: [estimate] 5 % of the CPU time, about 1 to 1.5 % of a token.
- Two core complexes (Ryzen 5 2600: 3 + 3 cores): threads take pieces from one shared counter, so any piece can go to any complex. One atomic step costs far less than a piece of about 20 µs, and the weights come from RAM on both sides. Nothing to gain by special placement, as far as the code shows; there is only one memory node.
- The host's gap between two steps is probably 0.1 to 0.3 ms (below 1 %), except when n-gram rows come from the SSD (item 10). Not worth a rebuild of the loop.

### Gaps
- Not measured: how long the card really waits in `moe_combine`, and in how many layers the CPU finishes first. The share of layers without any miss decides how much item 2 can bring.

## CPU kernels on AVX2: what is still scalar or repeated?

### Takeaway
For IQ3 only the codebook look-ups are still one by one, and they cannot be avoided in the 3-bit form. The rest is small: two missing prefetches, the IQ4_XS scales, and an activation function whose cost is tiny.

### Cited Findings
- [code] Signs and scales of a block are unpacked together since patch 12 (`iq3.rs` l. 146-166); 2 and 3 tokens on one expert share the unpacking (`dot23`, l. 113-121).
- [measured: us, two cores of an Intel Xeon] patch 12 took the experts from 3.8 to 7.3 GB/s — `RUSTING_PATCHES.md`, README l. 1110. No figure for a Ryzen exists.
- [code] `values = ops::silu(g) * u` calls `exp` once per value (`cpu_moe.rs` l. 5304, `ops.rs` l. 14). [estimate] 512 values × about 110 experts are 56,000 calls, about 0.05 to 0.1 ms a token on six threads. Not worth it: a vector `exp` changes the last bits.
- [code] `k` weighted sums of 2,048 numbers run on one thread at the end (l. 5367-5369): a few µs a layer.
- [code] `STRATA_HUGEPAGE` exists (`gguf.rs` l. 510); [measured: gredo11dev] 8.5 instead of 36 tok/s on the laptop. Swapping stays inside 4 KB pages; row prefetch hides most page walks. Nothing new to do.

### Inferences
- Cache blocking brings nothing for one token: each weight is read once, the 2 KB input stays in L1.
- The build "for any AVX2 CPU" wrote 22 % faster than the native one on an i5-10400 [measured: nicoloproietti]. That points to code generation, so the machine code of `iq3xxs::<1>` and `dot2_iq4xs_packed` on `znver1` is worth one look before rewriting kernels.

### Gaps
- GB/s per type on a Ryzen 5 2600 and on the laptop's CPU. `examples/cpu_expert_bench.rs` needs no model and no card and would settle items 2, 6 and 7 in a minute. This is the first thing to run.

## Which experts are on the card, and what else takes room there?

### Takeaway
A saved ranking from the last run exists already. The weak spots are equal shares for unequal layers and the rules around prompts and memory (items 2 and 3). The other room on the card is mostly fixed weights; only some tens of MB of scratch are avoidable.

### Cited Findings
- [code] The start does use the last run's ranking: `profile_path()` is read and scaled into `counts` (`expert_cache.rs` l. 341-363), saved after requests or at exit. Its memory (`LONG_KEEP` 0.999 per swap round) is about 16,000 tokens in `serve`, one profile for all kinds of text.
- [code] A newcomer needs 1.5 times the count plus 2 (l. 1134); 16 swaps **per pool** every 16 tokens, so up to nine a token over nine pools.
- [code] Scratch buffers have 17 rows (`pub const TMAX: usize = 17;`): `gpu.zeros::<f32>(TMAX * c.n_vocab)` (l. 2274) and per recurrent layer `gpu.zeros::<f32>(TMAX * channels)` (l. 1882). [estimate] 52.6 MB in all (17 MB scores, 18 MB working rows, 17 MB snapshots' inputs); with one draft 5 rows would do: 37 MB less, about 28 experts.
- [estimate] The router matrices are F32 (2,048 × 256 × 41 = 86 MB). As BF16 43 MB and 0.2 ms a token on a GTX 1660 less; answers change minimally.
- **A correction to our own number:** the simulated plan (2,125 MB of fixed weights, 1,706 to 1,722 experts) uses `make_synthetic_model.py`, which writes the hyper-connections as BF16 also in its "iq3" form, while the UD file has Q8_0. So the real UD file should leave about 325 MB more, roughly 245 more experts, than our README says. [inference; the server's start line with the number of experts settles it]

### Inferences
- Choosing by latency instead of hits: within one kind of layer both are the same, because CPU time grows evenly with the misses. Between kinds they differ (item 2). A second effect is that the first miss of a layer is partly hidden behind the card's own work, so misses spread evenly over layers are cheaper than misses in a heap. That needs the measured wait per layer first.
- Two or three profiles (code, prose, tools), picked by how well they match a new prompt's routing, are the larger form of item 3. Only worth it if the replay shows that a chat's first few hundred tokens miss clearly more.

### Gaps
- No hit rate of these two PCs is in our logs or notes. The engine prints hits and swaps at the end of a run.

## Drafts (MTP): what limits their gain here?

### Takeaway
A second token costs about half a plain step here, because its experts are mostly others and mostly not on the card. So a draft pays only from about 50 % certainty on, and today the first one is checked at any certainty.

### Cited Findings
- [measured: others] +16 % with one draft on a GTX 1660 SUPER, no more with 2 or 3; +9 % on the tester's GTX 1660 (single runs); 40.2 against 35.4 on the RTX 2060 in another window — `05-output-speed.md` rows 7, 8; README 1.1b.
- [measured: LuckySpec's authors] 16.9 different experts a layer with two drafts instead of 8; two real tokens share about one expert in five (row 39).
- [code] More than one draft needs 11 hits in 12 steps while experts are on the CPU (`(11, 11)`, `gpu_model.rs` l. 1106-1110), and one more saved state of the recurrent layers (about 66 MB, 50 experts) for each further draft (`nsnap`, l. 1847, 1880-1881; `delta_snap_stride` is 1 on CUDA).
- [code] A wrong draft costs a copy of the state back (`rollback`, l. 5595), not a new computation. Its experts were computed for nothing.
- [code] In a check the CPU handles tokens that share an expert together (`MultiExpertScratch`), but computes the unsure token's experts with the same priority as the sure one's.

### Inferences
- [estimate] Break-even: with a cost of 1.53 plain steps for a draft step, 0.05 of it for drafting, a draft must be right in more than 48 % of the cases. SpecFit measures exactly this while running.
- The sure token's result cannot be used before the unsure one's: both go through one kernel start per layer. Splitting them would double the starts. Not proposed.
- Leaving out the update of the recurrent state until a draft is accepted would free the 66 MB copy, but costs reading and writing the state again (about 0.7 ms on a GTX 1660) for about 50 experts (0.2 ms). Not worth it.

### Gaps
- How sure the draft head is and how often it is right at each level. `STRATA_MTP_TRACE=1` prints the drafts, not their probability; one more number in that line would allow setting the threshold offline.
