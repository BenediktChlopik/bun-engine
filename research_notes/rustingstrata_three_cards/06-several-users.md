# Several users at once (2 to 8 chats) on one small card with part of the experts in RAM

Written 28 December 2026. "RS" = RustingStrata 1.9.1 (5090dc56), "Strata" = Niko1221/Strata, local copy of 25 December 2026 (464a7bde).
Files marked (local) were read in the local copy; the link points to the same file.

## Short answer
I found no measurement of several chats on a 6 GB card. The nearest ones are from an RTX 3060 with only 14 to 22 % of the experts on the card, about what 6 GB hold:
2 chats together write 0.99 to 1.07 times, and 4 chats 1.15 to 1.3 times, what one server with drafts writes when it serves them one after the other. So on 6 GB a queue
(`--parallel 1`, drafts on) is as fast in total up to 2 chats; sharing a step mainly shortens the wait. On the RTX 3060 with IQ3_XXS and the window in RAM, `--parallel 4` is worth it.
The bigger loss on 6 GB is reading old text again and changing chats: on a GTX 1660 SUPER four agents in turn spent about 80 % of the time on it. RS 1.9.1 repairs one cause; three others are still in its source.

## Findings

### 1. Measured speeds
| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| RS, Qwen4-35B UD-Q5_K_M, RTX 3060 12 GB, 30 GB RAM, `--parallel 16 --ctx 4096 --kv q8`, 2,266 of 10,240 experts on the card: 1 / 2 / 4 / 8 / 16 chats write 44 / 62 / 73 / 72 / 67 tok/s in total, 45 / 31 / 18 / 9 / 4 each | [HOSTING.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/HOSTING.md) (local) | 7 Dec 2026 | primary | high; short prompts, best of 2 runs |
| The same file and PC, `--parallel 4`, 400-word prompts: 2 / 3 / 4 chats 65.6 / 70.2 / 79.3 in total. llama.cpp `-np 4`: 42.0 / 53.1 / 48.0 | [BENCHMARKS.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/BENCHMARKS.md) (local) | 4 Dec 2026 | primary | high for RS, medium for llama.cpp (one setting) |
| **The 44 is the wrong yardstick:** that server had given 16 chats their room. A server for one chat wrote 57.2 without drafts and 61.1 with `--mtp 1` on the same PC. Against 61.1, two chats together are 1.01 to 1.07 times and four 1.19 to 1.30 times as fast, not 1.4 and 1.7 | both files above; the division is ours | Dec 2026 | primary, our arithmetic | medium: prompts differ a little between the runs |
| RS, Qwen3.6 UD-Q2_K_XL, RTX 3060, `--ctx 4096`: 4 requests one after the other 90 tok/s, 2 together 139 (69 each), 4 together 164 (41 each), `--parallel 8` 149 (19 each). With windows of 16K f16 160, 32K f16 114, 32K q8 154. 6,779 to 6,876 of 10,240 experts on the card | HOSTING.md (local) | 6 Nov 2026 | primary | high |
| RS, Qwen3.6 UD-Q2_K_XL, Tesla V100 with **all** experts on the card: 1 / 2 / 4 chats 112 / 153 / 187 in total (1.36 and 1.67 times). So the limit at 4 is not only the CPU | [V100-results.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/V100-results.md) (local) | 8 Nov 2026 | primary | high; one round |
| Strata, Qwen3.6 UD-Q4_K_XL, RTX 3060, about 37 of 256 experts per layer on the card: 1 / 2 / 4 chats 64.0 / 85.1 / 99.3 without drafts; llama.cpp `-np N -ncmoe 28` 41.1 / 52.5 / 63.0. **Against one at a time with drafts, 2 / 4 / 8 chats give 0.99 / 1.15 / 1.10 times**, and a chat alone loses 3.5 / 4.3 / 12 % (8K window) | [QWEN36.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/QWEN36.md) (local) | Strata 0.1.45, undated | primary | high: 5 pairs, medians |
| Strata, IQ3_XXS (by the settings Qwen3.8-Flash-Next), RTX 3060, 32K: **queueing is faster than slots**: 52-57 in total in a queue, 33-42 in slots. One chat alone 61 without slots, 41 with 2, 38 with 4, because the experts' room falls from 5.1 to 3.25 and 1.4 GiB | [native-parallel.mjs](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/app/host/server/native-parallel.mjs) (local) | 20 Oct 2026 (log of the queue), slots undated | primary (comment in the source) | medium: the queue agrees with a [log](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/bench-results/2026-10-20-0.2.1-bench/p2003-rtx3060/run2-with-commit-and-optional-concurrency/README.md) (52 to 56 for 4 requests), the slots have none; larger model than ours |
| Strata, Flash-Next Q2_0, RTX 5070 12 GB, 32K: 4 chats 63.1 in slots against 70.7 one after the other, but the last first word comes after 1.8 instead of 11.2 s | [BATCHING.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/BATCHING.md) (local) | undated | primary | high, other model |
| Strata, Qwen4-35B Compact (11.5 GB), RTX 4090 held to 12 GB: 2 / 3 / 4 chats 106 / 117 / 122 in total with the prompt (1K), 63 / 66 / 66 with 8K prompts; 71 / 54 / 42 each while writing | [QWEN4_35B.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/QWEN4_35B.md) (local) | 14 Dec 2026 | primary | medium: a 4090 computes faster than a 3060 |
| Strata 0.2.27, the same model size, RTX 4070 Ti 12 GB, 30 GB RAM, 512K window in 4 bits, drafts on, 8 slots: one request about 93, 2 / 4 / 8 together about 90 / 89 / 89 | [Server Plus](https://serverplus.tw/en/insights/strata-qwen4-35b-a3b-uncensored-12gb-gpu-installation-guide) | 5 Dec 2026 | primary, practitioner | medium: no method given |
| Too much window kills it even on 24 GB: Strata, RTX 3090, UD-IQ4_XS, 4 x 256K: experts' room fell to 1,148 slots, one chat 304 → 55, four chats 181 (queue) → 53 | [Strata #7920](https://github.com/Niko1221/Strata/issues/7920) | 4 Dec 2026 | primary | medium: one report |

**Where it stops, and why** (from the source and the numbers above):
- *Step size.* For Qwen4 RS computes at most 4 chats per step (`STRATA_STEP_ROWS`, up to 16, undocumented), so 8 chats take two steps. The step for 16 and more chats (`STRATA_BATCH_MIN`) and reading several
  prompts together exist only for models without hyper-connections, n-gram table and sparse attention, so **never for Qwen4** ([gpu_model.rs L2003](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/gpu_model.rs#L2003-L2015), local; confirmed by the author of [PR 581](https://github.com/RustingStudio/RustingStrata/pull/581)). High.
- *CPU experts.* The first table row fits about 12 ms per step plus 10.7 ms per chat (our fit). Even endless chats would stay below about 95 tok/s there. Different chats need different experts. Medium.
- *Room on the card.* Even with the window in RAM each chat keeps 64 MiB of state and a search index of 1,280 bytes per token **of `--ctx`, not of the chat's length** on the card: 144 MiB at 64K, 224 at 128K, 384 at 256K, or 118 / 184 / 316 experts
  of this file ([L1484](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/gpu_model.rs#L1484), local; our arithmetic). High.
- *RAM.* The window takes 10,880 bytes per token in q8 and about 5,340 in q4: 2 GiB hold 197,000 or 402,000 tokens. On 6 GB about 10 GiB of experts are needed from RAM, so on a 16 GB PC only some 2 to 3 GiB are left for all chats together. Beyond that, experts come from the SSD. Our arithmetic, medium.

### 2. What others have and RS 1.9.1 lacks
RS = its source at v1.9.1, 27 December 2026, primary, read in the local copy.

| Feature | RS 1.9.1 | Others, with the measured gain and source | Date, kind | Confidence |
|---|---|---|---|---|
| Drafts while several chats write | none ([main.rs L1240](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/main.rs#L1240)) | Strata `--batch-mtp`. **RTX 3060: 2 chats 33.8 → 37.2, 4 chats 38.4 → 42.5, but one alone 37.8 → 35.6 and 400 MiB less for experts: "not worth it on a small card"** (native-parallel.mjs). On a large card (RTX PRO 5000) 0 to +39 % (BATCHING.md). llama.cpp drafts with `-np` too ([#34922](https://github.com/ggml-org/llama.cpp/issues/34922)); no gain found | undated; 16 Dec 2026; primary | medium: one card each |
| Drafts for a chat that is alone on such a server | none | Strata switches by itself. A draft head that had read another chat got as many drafts accepted (140 of 172 against 140 of 173), so one head without a copy per chat is enough (BATCHING.md) | undated, primary | high |
| Drafts from repeated text, shared by all chats | only with one slot ([L1302](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/main.rs#L1302)) | llama.cpp `ngram-mod`: one table for all slots ([docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md), through Context7); no measured gain for several chats | read 28 Dec, primary | medium |
| The finished reply stays in the cache | **only with `--parallel 1`** ([L5984](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/main.rs#L5984-L5988)). With slots every next turn reads the last reply again. No pull request changes that | Strata keeps it in the slot (BATCHING.md) | primary | high; the effect is not measured |
| Same system prompt for all | yes, **for one key**: the state after it is copied from RAM. Users with keys of their own read it anew. One shared copy is on the [roadmap](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/ROADMAP.md) | the same in Strata (DETAILS.md) | primary | high |
| Points inside a prompt to go on from | one slot only ([L3868](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/gpu_model.rs#L3868)) | [PR 581](https://github.com/RustingStudio/RustingStrata/pull/581) (open) adds them for slots: a rewritten prompt of 24,052 tokens 24.6 → 5.8 s, 64 MiB and 21-28 ms per point, RX 6900 XT, Qwen4 Q4_K_S, same answers. Supports our patch 21 | 22-24 Dec 2026, primary | high |
| Idle chats in RAM | `--cache-ram`. Since the repair of #565 a chat whose reply was kept (`--parallel 1`) is stored **twice** ([L3927](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/gpu_model.rs#L3927-L3943), [L4188](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/gpu_model.rs#L4188-L4201)), so 2 GB hold one chat of some 95,000 tokens in q8 | Strata, eight agents in turn: 792 → 454 s once the cache held all of them (2x P100, [DETAILS.md](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/DETAILS.md), local) | Strata 0.1.57, primary | high for RS (source); medium for Strata, one run |
| Idle chats on the SSD | by hand (`--slot-save-path`), or `--prompt-cache`, which writes up to 4 whole chats **anew after each request** ([L3963](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/gpu_model.rs#L3963-L4015)): gigabytes per turn with long chats | Strata: 63,025 tokens saved in 0.65 s and back in 1.05 s, against 25.5 s to read them (RTX 4070 Ti, DETAILS.md). llama.cpp `--cache-disk`, experimental ([README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), through Context7). [PR 647](https://github.com/RustingStudio/RustingStrata/pull/647) (open) stores equal blocks once; no speed given | Strata 0.1.38; PR 26-27 Dec 2026; primary | high for RS (source), medium for the times |
| Room for windows shared by the chats | no, every slot takes the whole `--ctx` | Strata maps it as needed: 4 chats on 24 GB wrote 17 each before and 80 after (QWEN4_35B.md). llama.cpp: one pool, and the newest chat pauses when it is full (README above) | 14 Dec 2026, primary | medium |
| Fair queue, limits | yes: the key with the fewest slots first, then the oldest ([L6465](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/main.rs#L6465)); `--max-per-key`, `--max-waiting`, `--max-tokens`, a usage log. No priorities, no token budget | Strata: short prompts first, a long one gives way (BATCHING.md) | primary | high |
| Writing goes on while a long prompt is read | yes, equal time for both ([L6665](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/main.rs#L6665)) | llama.cpp has the opposite fault: with `-np 2` the other chat fell from about 5 to 0.1-0.5 tok/s for a whole 24K prompt (RTX 4060 Laptop 8 GB, 62 GB RAM, Qwen4 IQ4_XS, experts and window in RAM; #34922) | 16-25 Dec 2026, primary | high |
| Size of the cache for idle chats | set by hand | New paper, [EfficientAgent](https://arxiv.org/abs/2609.33762) (passages read): it helps only if it holds the text of all *other* chats, (chats - 1) x length x bytes per token. Below that, 79 % of the stored blocks were thrown out before their next use; from 5 to 20 GiB per card, where the rule asked for 11.4, 93 % less was read again and the job took 39 % less time (eight H20, Qwen3-Coder-30B). Long chats that cannot stay are not stored. Same answers | Sept 2026, primary | high for the rule, low for its size here |

### 3. What users and authors say
| Claim | Source | Date | Kind | Confidence |
|---|---|---|---|---|
| **GTX 1660 SUPER 6 GB**, Qwen4 UD-Q4_K_XL, 256K q8 in RAM, `--chunk 2048 --mtp 1 --parallel 1 --cache-ram 32768`, RS 1.8.6, 256 GB RAM: four OpenCode threads in turn lost 2 h 13 min of 2 h 47 min to reading old text again. Chats with the same system prompt pushed each other out | [#565](https://github.com/RustingStudio/RustingStrata/issues/565) | 21 Dec 2026 | primary, raw log | high |
| The same log: a chat of 137,000 tokens needed 460 s when it was lost and 20.8 to 23.6 s when it was in the cache, although only 1,097 and 1,961 tokens were new. All in all 317 to 271 tok/s for long prompts, 53 to 83 for these short turns; it wrote 36 to 44 | #565 | 21 Dec | primary | high |
| Of these 21 to 24 s about 11 to 15 are not explained by the new tokens. They grow with the length of the outgoing and the incoming chat, which fits the copying of both windows (from RAM to RAM, but by the card's copy engine) | our reading of #565 and the source | 28 Dec | our estimate | **low: must be measured** |
| Repaired in 1.9.1: both the reply and the text before it are kept when chats with one system prompt alternate | [067d3148](https://github.com/RustingStudio/RustingStrata/commit/067d3148) (local), #565 | 27 Dec | primary | high; the reporter has not confirmed it |
| Wishes: drafts with `--parallel` for subagents (#611, open), or at least when only one slot is busy (#618, closed; RS now warns) | [#611](https://github.com/RustingStudio/RustingStrata/issues/611), #618 (issue records) | 24 Dec | primary | high |
| Open fault: too many experts are placed, then every request fails until a restart, while `/health` says ok (`--ctx 65536 --mtp 2`) | #619 (issue record) | 24 Dec | primary | medium: one report |
| Advice of others for small cards: Strata's rule gives a 6 GB card **one** request at a time and 12 GB 1 to 3; slots may take at most a fifth of the experts' room | [qwen4_family.py](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/terminal/strata_control/qwen4_family.py), native-parallel.mjs (local) | Dec 2026 | primary | high |
| A user of RS 1.8.6 on 16 GB keeps one slot for the drafts and gives all agents the same first words, letter for letter | [playbook](https://agabrielcozmin.github.io/local-ai-16gb-playbook/) | Dec 2026 | opinion with own runs | medium |

## What to do on which card
Speeds in the table are expectations, not measurements. "Our patches" = `patches/rustingstrata`.

| | GTX 1660, RTX 2060 (6 GB, 16 GB RAM) | RTX 3060 (12 GB, 16 GB RAM) |
|---|---|---|
| Start with | `--parallel 1 --mtp 1`, chats wait their turn | `--parallel 4 --ctx 65536 --kv q8 --kv-host all --chunk 2048` |
| If short waits matter more | 2 chats at 128K or 4 at 32K to 64K (keeps to Strata's rule: at most a fifth of the 2.3 GB of experts, a simulated figure) | up to 5 at 256K fit the card by the same rule; the RAM is the limit |
| Needs our patches | 13 and 14 for more than one chat: 1.9.1 counts a window in RAM as video memory and makes one slot of any `--parallel` at 256K | 14, or 1.9.1 locks the whole windows at the start (4 x 64K q8: 2.7 GiB) |
| All chats together, active and parked | about 200,000 tokens in q8, 400,000 in q4 (q4 changes answers) | about 500,000 in q8 (our arithmetic) |
| Total to expect | 2 chats: the same as in a queue. 4 chats: 1.15 to 1.3 times (from the RTX 3060 with 14 to 22 % of the experts) | 4 chats between 79 (Qwen4 Q5_K_M) and 160 tok/s (Qwen3.6 with 66 % of the experts on the card, which is what IQ3_XXS would reach by our arithmetic) |
| For all | `--max-tokens 4096`, **no** `--prompt-cache` with long chats. Keys: *either* one for all who trust each other (the system prompt is read once; first come, first served; no `--max-per-key`; `cached_tokens` shows what others have read) *or* one each (fair turns, `--max-per-key 1` or 2, but everybody's system prompt is read and kept separately) | the same |

In 1.9.1 `--parallel` above 1 turns `--chunk dynamic` into a fixed 4,096, too much for 6 GB; give `--chunk 1024` or `2048`, or use our patch 16.

**Changes to the code, best first.** None changes answers beyond the usual rounding.

| What | Cards | Expected effect and where it comes from | Effort |
|---|---|---|---|
| **1. Let `rusting tune` compare with the queue:** the same load on `--parallel 1` with drafts, and recommend slots only if they win. Drop the try `STRATA_BATCH_MIN=4`: it does nothing with Qwen4 | all | avoids a slower setting; both RTX 3060 results above show the danger | small |
| **2. Keep the reply with `--parallel`** (`keep_reply` when a slot is done; `reply_base` per slot) | all | the next turn does not read the last reply again: 5,262 tokens (#565) are about 18 s at 300 tok/s | small to medium |
| **3. Store a parked chat's window once** (the shorter state points into the longer one; the engine's own comment says so), and move windows in RAM by the CPU or by exchanging buffers | 6 GB above all | twice as many parked tokens per GB. Perhaps 10 s less per change of long chats: measure first with `STRATA_VERBOSE=1` | small, exchange medium |
| **4. Let a wave of patch 20 hold pieces of several chats:** load a layer's experts once, then compute the waiting piece of each chat | 6 GB above all | agents add 600 to 2,000 tokens a turn, and each turn copies nearly all experts. With k waiting chats up to k times less copying. RS does the like for Qwen3.6-type models; no measurement found | medium |
| **5. Drafts when only one chat writes** | all | +7 % (RTX 3060, BENCHMARKS.md) to +16 % (GTX 1660 SUPER, #592), only in those moments. Drafts for 2 to 4 chats at once: leave out (+10 % on the RTX 3060, and one alone gets slower) | medium |
| **6. Search index that grows with the chat**, and state and index of a sleeping chat in RAM | 6 GB, long windows | 4 chats at 256K with 32K each in use: 1.1 GiB, or about 900 experts more on the card | medium |
| **7. Try PR 647** as SSD store for idle chats, a small `--cache-ram` beside it | 16 GB RAM | a chat of 100,000 tokens is 1 GB: about a second from NVMe (Strata's figure) instead of 5 minutes of reading | small to try |
| **8. Do not store what cannot stay** (EfficientAgent's rule), or simply admit fewer chats | 16 GB RAM | keeps some chats warm instead of none | small |

Patches we have: 21 is supported by PR 581, 23 by the 53 to 83 tok/s of short turns in #565. No evidence against 19, 22 or 24 was found. Patch 22 can only choose 1 to 4 for Qwen4 unless `STRATA_STEP_ROWS` is raised.

## Contradictions
- **Slots or queue on an RTX 3060:** RS gains (44 → 73), Strata loses with Flash-Next (52-57 → 33-42) and gains a little with Qwen3.6 (1.15). It depends on how much of the experts' room the windows take and on the yardstick (with or without drafts).
- **More than 4 chats:** README of RS shows Qwen3.6 UD-Q5_K_M at 49 / 88.9 / 100.7 / 129.3 for 1 / 4 / 16 / 64 clients; the commit that built it measured 43.6 / 91.6 / 83.8 / 78.9 ([4ba87ffc](https://github.com/RustingStudio/RustingStrata/commit/4ba87ffc), 25 Nov 2026). The README itself admits 30 % spread.
- **HOSTING.md says prompts are always read one after the other.** From 5 slots on, the source reads them together for Qwen3.6-type models. For Qwen4 the sentence is right.
- **Drafts with CPU experts:** USAGE.md calls `--mtp 1` slower when most experts are on the CPU; BENCHMARKS.md (+7 %) and #592 (+16 %) say faster.
- **To correct in our README:** "more than 4 at once gain nothing" is right for Qwen4 with 4 chats per step; more per step is unmeasured. The gain of 4 chats against a queue with drafts is 1.2 to 1.3 times, not 73 against 44.

## Not found
- Any measurement of 2 or more chats on a GTX 1660, RTX 2060 or another 6 GB card, with any engine; or of UD-IQ3_XXS with several chats; or on a PC with 16 GB of RAM.
- A measured gain of reading several short prompts together with experts in RAM.
- What a change of chats costs in RS 1.9.1 (only 1.8.6, #565).
- The discussions of RS (the search page did not load) and the text of comments on #611 and #618. Reddit was not tried.
