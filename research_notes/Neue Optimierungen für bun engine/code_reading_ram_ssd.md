# Reading prompts, RAM and SSD in RustingStrata: what the code does and what could still change

State: 29 December 2026. Source read: `third_party/rustingstrata` (1.9.1 + 48 patches). Paths below are relative to its `src/`; others are relative to `/home/claude/bun-engine`.

**Labels.** **C** = read in the code. **M** = measured by the named person. **T** = small Python test of mine in this sandbox (2 cores, Linux 6.18, no MGLRU, no engine, no card). **I** = my inference. **E** = estimate, with its derivation. The engine was not compiled or run, and nothing here ran on a card.

**Figures used in the estimates**

- One expert is about 1.35 MB; there are 10,496 of them, about 14.2 GB (`new_papers.md`, `README.md` "hardware-load").
- A 6 GB card holds 1,706 experts at rest and 1,384 while a prompt is read in pieces of 2,048 (simulated, `RUSTING_PATCHES.md`). So 9,112 experts, about 12.3 GB, are streamed from RAM for every piece.
- A piece of 2,048 tokens on the GTX 1660 takes about 4.5 s if the RAM holds everything (from the 420-470 tok/s calculated in `04-input-speed.md`).
- SATA about 0.5 GB/s (`README.md` "bottlenecks").

## Ranked list of new changes

### Takeaway
The biggest item is one call that does not do what its comment says: experts streamed for a prompt are "released" with an advice that frees no RAM. If the experts are slightly larger than the free RAM, every piece then reads all of them from the SSD again. Next come a read-ahead that asks for the wrong experts, and a first token that waits until the experts are back on the card.

### Cited Findings

| # | Change | Where, and what it does today (C) | Gain (E) | Answers | Risk | Test without a card |
|---|---|---|---|---|---|---|
| 1 | **Keep a fixed set in RAM, really free the rest.** After the copy: experts of the set get no advice, the others `MADV_PAGEOUT`. Set = hottest off-card experts up to about 80 % of what the page cache can hold | `gpu_model/prefill.rs:1239`, `:1854` call `weights::cold`; `weights.rs:1096-1100` sends advice 4 = `MADV_DONTNEED`. Comment there: "Release cold streamed prefill experts from OS page cache". It only unmaps (T, below) | Only if the experts do not fit. SATA worst case about 80 -> 350 tok/s; nothing if they fit | same bits | wrong set size: too large brings the cliff back, too small reads more than needed. Needs a file the user owns or may write | T-style script with a memory limit; read counts from `/proc/self/io` |
| 2 | **Read ahead what the next layer will really need.** Three gaps: (a) only 16 experts of the next layer are asked for, (b) not the ones copied first, (c) the CPU's share is never asked for | (a) `prefill.rs:1723` `cold_ranges_for_next(self.m, next_il, 16)`; (b) `prefill.rs:1212-1223`; (c) `prefill.rs:1659`, then `:1717-1719` | Only while the SSD is read: up to about +35 % on SATA at 1 GB missing a piece; else 0 | same (with `--prefill-cpu` the CPU's share follows the clock, as today) | reading too far ahead pushes out pages not used yet: one layer, together with 1 | log the ranges sent against the ranges copied, tiny model on the stand-in |
| 3 | **First token before the experts move back, and move them back with read-ahead** | `prefill.rs:899-905`: `pf_end` and `adapt_experts` run before `Ok((logits, reused))`. `expert_cache.rs:716-742` puts them back one by one; no `Prefetch`, unlike `fill` (`:418`) | 0.1-0.15 s sooner per request above 256 new tokens if all is in RAM, 1-1.5 s if the SSD is read (SATA) | same bits | the first decode step must wait for the end of the move, or run with fewer experts | stand-in: same tokens, order of the log lines |
| 4 | **The n-gram rows of a prompt must not fill the RAM.** Keep the read-ahead, drop the pages behind each piece; or give `--ple-rows disk` a read-ahead | `model.rs:1107-1115`: one 4 KB page for each of 16 rows a token, up to 64 KB a token. With `disk` the function returns nothing (`:1108`), so `prefill.rs:481` has nothing to read ahead | up to 1.9 GB of page cache less behind 30,000 new tokens; tok/s only through 1 | same bits | rows used again are read again | count resident pages with `mincore` after a prompt |
| 5 | **Small side requests must not push long chats out of `--cache-ram`.** Park only above N tokens, and evict by tokens saved per MB instead of oldest first | `gpu_model.rs:5170-5187`: new state to the front, `self.parked.pop()` until it fits. `snapshot_saved` (`:4776`) has no lower limit | each chat saved from eviction: 100,000 tokens = about 4 minutes | same | a small chat is read again (1 s) | unit test of the order; `benchmarks/cache_sim.py` with the day's log |
| 6 | **Put a chat aside by handing over its buffer** when the window lies in RAM | `gpu_model.rs:4796` copies all rows with `g.get` into new memory, `unpark` copies them back (`:5557`) | about 0.6 GB less RAM at the peak and two copies less per change of chat, for 100,000 tokens in 4 bits | same bits | recorded graphs hold the old addresses: `graph_clear`; medium effort | stand-in: chats in turn, same bits |
| 7 | **The card waits while the host sorts.** Read the expert numbers on the side stream, and copy the rows for the CPU inside the CPU's job | `prefill.rs:1625-1626` starts the shared expert, `:1634` `g.get` then waits for the whole stream; `:1687` copies every row with `to_vec()` on the main thread | 2-5 % faster reading | same bits (side stream); CPU share as today | event order | stand-in: same bits; `STRATA_PF_PROF=1` for `moe_setup` on a card |
| 8 | **Fill the RAM after the start and while idle**, hottest experts first, as far as it holds | `weights.rs:958`, `:983`: `if read && fits_ram()`; with 16 GB nothing is read ahead at all | up to about 20 s less for the first prompt after a start on SATA | same | competes with the first request: stop when one comes | fake `fits_ram`, count the reads |
| 9 | **The CPU sends one row a token, not one a (token, expert) pair**, and keeps its buffers between layers | `prefill.rs:1911-1913`; `cpu_moe.rs:5445`, `:5449` allocate new for every layer | 1-3 % with `--prefill-cpu` | round differently (other order of the sum) | needs the weights on the host | compare with today's result on the CPU |
| 10 | **Small:** send each embedding once and spread it on the card | `gpu_model.rs:4243-4254` repeats it for every stream; `prefill.rs:1149` sends 32 KB a token, 64 MB a piece | under 1 % | same bits | none | same bits |

**Order I would take:** 2 (c) and 2 (a, b) first, a few lines each; then 3's read-ahead; then 1, which is worth most where the RAM is short; then 5. **Before building 1, measure whether the case exists:** `iostat 1` during a prompt of 22,500 tokens on each PC with 16 GB.

### Inferences
- 1, 2, 3 and 8 only pay if the SSD is read during a prompt. Nobody has reported that for these PCs. A hint that it happens: the laptop with 15.4 GiB read 416 tok/s, another RTX 2060 with 31 GB of RAM 542 to 855 with a larger file (M, `README.md` "bottlenecks" row 1; piece size, window and file differ, so it is no proof).
- **1 is a known idea, but not built:** `README.md` "Still open" item 2 and `04-input-speed.md` name a fixed set and `MADV_PAGEOUT`. New here: today's call frees nothing, the two places, and the test below.

### Gaps
- No time split of a prompt exists for these cards. `STRATA_PF_PROF=1` prints one line per piece and would settle 7 and 9.

## How does one piece of a prompt go through a layer, and what waits for what?

### Takeaway
An expert is copied twice: page cache to a pinned ring of 64 MB, ring to card. The ring copy is done by up to four threads while the card computes. The one serial point in every layer is reading back the router's choice.

### Cited Findings
- **Path of an expert (C):** mapped file -> `crew::copy(c, p)` into the pinned ring -> `memcpy_htod_async`. "One thread writes this memory at a fraction of the bus's speed", so at most four threads copy, in pieces of 64 KB — `cuda/mod.rs:1673-1705` (`htod_to`), `:235` (`RING: usize = 64 << 20`), `crew.rs` (`WIDTH: usize = 4`, `PIECE: usize = 64 << 10`).
- The direct way without the ring needs pinned pages. GeForce cards refuse to pin the mapped file, and the way round that is only taken when `fits_ram()` — `cuda/mod.rs:4445-4457`.
- **Order in a layer (C):** early copies of up to 48 experts -> attention or recurrence -> router -> **the host waits for the choice** -> host sorts tokens by expert -> read-ahead for the missed ones -> groups of 16 experts: copy group s while group s-2 is computed — `prefill.rs:1212-1247`, `:1634`, `:1717-1731`, steps comment "each copy has two steps of GEMMs to hide behind".
- **The serial point (C):** `dtoh` calls `self.wait()`, which waits for everything queued, also for the shared expert's two products started just before (`prefill.rs:1625-1626`). After it, no computing is queued until the host has planned the layer. The engine already has the better pattern: `begin_prefill_read` copies the hidden rows on a stream of their own into pinned memory — `cuda/mod.rs:1998-2020`.
- **With the CPU's share (C):** the rows it needs are copied one by one into new vectors, `needed.iter().map(|&row| all[..].to_vec())`, on the main thread — `prefill.rs:1687`. At 2,048 tokens and 8 KB a row that is up to 16 MB a layer (I: row width from "32 KB a token", four streams).
- **The CPU's experts are missing from the read-ahead (C):** `split_cpu_experts(&mut missed, ...)` takes them out of `missed` (`:1659`), and the reader gets only `missed` (`:1719`). While writing, the CPU worker does ask for its experts — `cpu_worker.rs:397-415`. So with `--prefill-cpu`, which the launcher sets, an expert of the CPU's share that is not in RAM comes by page faults.
- **A side effect (C, I):** that waiting counts as the CPU's computing time, and `adjust_cpu_frac` then lowers the CPU's share by 0.02 — `prefill.rs:176-179`. A busy SSD thus switches the CPU's help off step by step.
- **Early copies and hints do not match (C):** the early ones are the off-card experts with the lowest numbers, `(0..c.n_expert).filter(|&e| cache.slot(il, e) < 0)`, cut at 48 (`:1217-1222`); the hint asks for the 16 *hottest* (`expert_cache.rs:1053`). The variant "predicted" that would match needs pinned experts, so it never runs here (`prefill.rs`, `g.host_is_pinned(w.data)`).
- **Piece size on 6 GB (C):** the largest piece whose buffer fits what is left after the margin and the attention buffers, `fit_chunk(...)` — `gpu_model.rs:2282`, `:2320-2323`; capped by `STRATA_CHUNK_MAX` (launcher: 2,048 on GTX 16, 4,096 else) and by 8,192 with the draft head's window (`:123`). A prompt is then cut into equal pieces rounded up to 256 — `pf_grow`, `:4029-4055`.
- **At rest the buffer holds 256 tokens** — `main.rs:49-50` (`unwrap_or(256)`). Any request with more new tokens grows it, which drops experts from the card, clears the recorded graphs, and undoes both afterwards.

### Inferences
- **Gain of 2 (E):** the SSD can work through the whole piece, not only from the router on. On SATA 4.5 s of computing hide up to 2.2 GB. With 1 GB missing a piece takes 4.5 s if fully hidden, about 6.1 s if a fifth is: +35 %. The share hidden today is a guess.
- **2,048 tokens use nearly all 256 experts of a layer** (`04-input-speed.md` rows 1-2), so the whole next layer can be asked for without knowing the router's choice.
- **Gain of 7 (E):** 16 MB of row copies take about 2-3 ms, the shared expert about 1-3 ms (guess), 40 layers: 0.1-0.25 s of 4.5 s.
- **Gain of 9 (E):** 5,000 pairs a layer on the CPU are 40 MB of results over PCIe, 2,048 summed rows 16 MB; 24 MB less at 12 GB/s = 2 ms a layer = 0.08 s a piece, plus about 100 MB a layer of new memory that is no longer zeroed. The 5,000 are an assumption (30 % of 16,384).
- **`STRATA_CHUNK_MIN=512` costs little:** about 60 MB of the card, some 45 of 1,706 experts (E: 322 experts for 1,792 more tokens). The tuner tries it already (`scripts/launchers/rusting_tune.py:68`). On the server's day 88 of 231 reads had 128 to 511 new tokens (M, `README.md` "gtx-1660-server-day"); those above 256 would no longer move experts.

### Gaps
- How many experts the CPU really takes on a Ryzen 5 2600 is not known; `cpu_frac` starts at 0.5.

## How does the model lie in RAM, and is something held twice?

### Takeaway
The file is mapped and lives in the page cache. With 16 GB every safeguard that keeps experts in RAM is off, because all of them ask "does the whole file fit?". While prompts are read, no code frees a page.

### Cited Findings
- `fits_ram()` = mapped files + 4 GiB <= RAM that was free at the start — `weights.rs:614-623`. 17.2 GB never pass that on 16 GB. Then there is no preload (`:958`, `:983`), no `mlock` (`gguf.rs:284-285`) and no pinning (`cuda/mod.rs:4457`).
- **`MADV_DONTNEED` frees no RAM here (T):** 1 GB file, mapped, read, advised as `cold` does: 100 % of its pages stayed in RAM. `MADV_PAGEOUT`: 0.1 % stayed, 0.12 s for 1 GB. The engine uses `MADV_PAGEOUT` only at the load (`drop_cached`, `expert_cache.rs:420-431`).
- **The cliff (T):** a 1,280 MB file in 448 KB pieces, read six times in order with the engine's advice (`WILLNEED` in 128 KB steps, copy, then as named), RAM limited to 1,126 MB (file = 1.14 x limit; the engine: 12.3 GB against 10.8-13.4 GB, I):

| After each copy | Read from the disk in passes 2 to 6 |
|---|---:|
| `MADV_DONTNEED` (as today) | 1,279 MB each |
| nothing | 1,279 MB each |
| **80 % fixed: nothing; the rest: `MADV_PAGEOUT`** | **255 MB each** |
| as today, limit 1,408 MB (all fits) | 0 |

- **Held twice (C):** the coldest third of the experts on the card also stays in the page cache on purpose, "since `swap` moves those off the card" (`expert_cache.rs:420-424`): about 570 x 1.35 MB = 0.77 GB. The 2.1 GB of dense weights are not advised after the upload (no `cold` or `drop_cached` in `gpu_model.rs`). Both are the first the kernel can drop, so this only counts while the RAM fills up (I).
- **Known and not counted as new:** `--arena`, `mlock` and `STRATA_HUGEPAGE` do not suit 16 GB (`08-files-and-machine.md`); huge pages took the laptop to 8.5 / 40 tok/s (M, `README.md` "rtx-2060-measured").
- **n-gram table (C):** 16 rows a token, scattered, each a 4 KB page (`model.rs:1107-1115`; `Prefetch` in batches of 256 tokens, `prefill.rs:481`). They stay in the page cache. Another user saw them push the experts out on 64 GB, with another model (M, `08-files-and-machine.md:116`).

### Inferences
- **Gain of 1 (E), SATA worst case:** today 12.3 GB / 0.5 GB/s = 25 s a piece = 80 tok/s. With the set 12.3 x 0.2 = 2.5 GB = 5 s, mostly beside the computing: 5-6 s = 350-400 tok/s. On an SSD with 2 GB/s: about 6-10 s against 4.5-5 s. **If everything fits: no gain.** Patch 20 (8,192 tokens a pass) cuts the reads to a quarter as well; the two add up.
- The fixed set should be the hottest off-card experts: writing needs the same ones. The counts are there (`cold_experts`, `expert_cache.rs:1041`).
- **Size of the set:** from `MemAvailable` plus the cached part of the file, checked again before each prompt, because the window and parked chats grow.
- **4 (E):** 30,000 tokens x 64 KB = 1.9 GB if no row repeats; real text repeats, so less.

### Gaps
- My test used Linux 6.18 without MGLRU and a memory limit, not a full PC. A kernel with MGLRU may behave better today.
- Whether `MADV_PAGEOUT` works in the server's container: it needs an owned or writable file, and gives no error if not (my knowledge of the kernel, not looked up).

## How is a missing page read from the SSD, and what about SATA?

### Takeaway
One background thread asks for missed experts with `MADV_WILLNEED` in steps of 128 KB; what it did not ask for comes by page faults. For SATA more parallel reads bring little; asking earlier and reading less is what counts.

### Cited Findings
- `Prefetch` is one thread with a queue, in the order sent — `weights.rs:1141-1155`; steps of 128 KB because "one call reads at most one readahead window and silently skips the rest" — `:583-592`.
- It starts anew for each piece and is joined at its end (`prefill.rs:1118`, `Drop` in `weights.rs`), so nothing is read ahead from the last layer of a piece to the first of the next (C, I).
- Without it: up to four copy threads fault, 64 KB of copying each (`crew.rs`), and each fault reads one window.
- No `io_uring`. `O_DIRECT` exists for the rows of the n-gram table only — `weights.rs:692-760`. Direct reads for experts are a known open idea (`04-input-speed.md` rows 18-22).
- The order in the file: experts of a layer are next to each other per matrix, so neighbouring numbers are read in one run (`chunk_by(|a, b| *b == a + 1)`, `prefill.rs:1719-1720`).

### Inferences
- **SATA:** at 0.5 GB/s the link is full with a few 128 KB reads in flight. `io_uring` or `O_DIRECT` alone would bring little there; on the laptop's NVMe more.
- **Looked at, not worth a patch by itself:** replacing the mapped copy with `pread` to save page faults. In my test (T) mapped, mapped with the pages dropped, and `pread` all copied at 5.5-8.9 GB/s, with more noise than difference.

### Gaps
- Which SSD the laptop has is not in the files I read.

## The chat cache: how large, what is copied, what goes first?

### Takeaway
A parked chat costs 66 MB plus about 5.2 KB a token in 4 bits. The oldest goes first, whatever it would cost to read again. A chat larger than `--cache-ram` is dropped without a visible message.

### Cited Findings
- **Size (C):** recurrent state 66 MB (`RUSTING_PATCHES.md`), window 5,200 bytes a token in 4 bits (`scripts/launchers/rusting.py:220`): 100,000 tokens = 0.59 GB.
- **Limit (C):** below 24 GiB the launcher gives `min(2048, max(256, what is left))` MB — `scripts/launchers/rusting.py:855`. By its own plan a PC with 15.5 GiB and a 6 GB card gets at most about 1,800 MB, and 256 MB if other programs hold 2 GiB (I: 16.0 - 4.2 + 0.3 = 12.1 GiB needed). 256 MB hold a chat of about 39,000 tokens.
- **Too large (C):** `if size > cap { ... return Ok(None) }`, told only at the detail level — `gpu_model.rs:4784-4787`. Without `--shelf` the chat is then read again in full.
- **Eviction (C):** `while total > self.cache_ram && let Some(p) = self.parked.pop()`, newest first in the list — `:5183`. Checkpoints inside a chat share the limit; `save_branch` makes none when it is full (`:4829`).
- **A side request (C):** with one slot, a title or summary parks the long chat (one full copy), then takes it back (second copy) and is parked itself with at least 66 MB.
- **Such requests exist (M):** six of 29 to 407 tokens on the server's day (Strata) — `README.md` "gtx-1660-server-day". For Strata the launcher sets `--conversation-cache-min-tokens 2048` against this; RustingStrata has no such rule (C).
- **Copies (C):** the window already lies in RAM (`cuda/host_steps.rs`), yet parking copies it through the driver into new memory (`:4796`), and `unpark` parks the current chat before the old one is written back (`:5540-5557`).

### Inferences
- **5 (E):** six side requests take about 6 x 69 = 414 MB, as much as a chat of 67,000 tokens. Saved per MB: a chat of 100,000 tokens 0.4 s, a side request 0.01 s (at 420 tok/s). Keeping states by that figure never drops the long one first.
- **6 (E):** today the peak is the live window plus its copy plus the chat that comes back, three times 0.59 GB; with handed-over buffers it is two.
- At 256 MB of cache `--shelf` matters more than either. It exists (patch 37) and is off.

### Gaps
- How often chats are lost this way on RustingStrata: no server log of it with real chats is in the repository.

## What delays the first token and the start?

### Takeaway
The first token waits for the prompt and then for the experts to move back to the card. The first prompt after a start reads up to 12 GB from the SSD, because nothing is preloaded with 16 GB.

### Cited Findings
- `prefill_cached_body` returns the scores only after `pf_end` (buffer shrinks, experts come back) and `adapt_experts` (up to a tenth of the pool changes places in the server) — `prefill.rs:899-905`, `expert_cache.rs:1005-1025`.
- Experts coming back are read from the file: the launcher sets `STRATA_PF_PARK_MB=0`, and `restore_slot` calls `place_in` one by one without read-ahead — `expert_cache.rs:716-742`. The engine logs it: "expert slots for the prefill buffer: N out ... M back ... at X GB/s" (`:688`). Nobody has sent such a line yet.
- **Measured nearest to it (M):** laptop, server running: 2,782 new tokens at 349 tok/s, first word after 8 s — `README.md` "rtx-2060-measured".
- The warm-up reads 512 tokens (`serve.rs:271-279`), too few to bring all experts into RAM (I: about 200 of 256 a layer). The deferred preload behind it does nothing when the file does not fit (`gguf.rs:561`).

### Inferences
- **3 (E):** 322 experts back plus up to 170 swaps = 0.66 GB: 0.08-0.13 s at 5-8 GB/s from RAM, 1.3 s at 0.5 GB/s. On the server's day about 107 to 195 of 231 reads would have had more than 256 new tokens, so in all 15 s to a few minutes a day. It is felt at the first word, not in tok/s.
- Simplest form: sample and send the first token, then call `pf_end`. Second step: put the experts back beside decode steps; `upload_swaps` / `commit_swaps` (patch 11) already do that for swaps.
- **8 (E):** the warm-up leaves about a fifth to a half of the RAM's share unread; on SATA filling 10 GB takes 20 s, which today falls into the first prompt.

### Gaps
- How long clearing and recording the graphs takes after each grown prompt is not known.
