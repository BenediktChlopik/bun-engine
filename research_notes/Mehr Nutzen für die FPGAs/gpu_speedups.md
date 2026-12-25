# Raising tok/s for Qwen4-35B-A3B on RTX 2060 6 GB + GTX 1660 6 GB (state 2026-12-24)

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

## Which software methods give which speedups? (ranked)

### Takeaway
The largest reported gains on 6 GB cards come from switching engine to Strata (llama.cpp 32 to 54-59 tok/s, with DFlash2 and OS tuning 71-89, RTX 3060 Laptop, Windows) or from a CPU share of cache misses plus DFlash2 within llama.cpp-type engines (about +40-80 %). No source measured the user's exact pair (2060 6 GB + 1660 6 GB). Strata is a different engine, so the TritFabric FPGA plugin (llama.cpp) would not work in it.

### Cited Findings
Ranked by size of measured gain (each is one person's machine; not comparable with each other):

1. Engine switch to Strata, RTX 3060 Laptop 6 GB, Windows 11, IQ3_XXS, 7.5K prompt: llama.cpp b13146 (-ncmoe 34, MTP2) 32.0 tok/s; Strata stock without drafter 54.4; tuned 59.7; tuned + DFlash2 60.2; + 2 MB large pages and desktop on iGPU 74.8 (short prompt 89.3). Real agent sessions 70-78 tok/s. The llama.cpp reference was not tuned with an expert cache. — [Strata issue #9394](https://github.com/niko1221/strata/issues/9394)
   - Same report: MTP inside Strata made decode slower (54.4 to 39.4). — [Strata issue #9394](https://github.com/niko1221/strata/issues/9394)
2. GTX 1660 Ti 6 GB with Strata, IQ4_XS, 128K, desktop on iGPU: about 58 tok/s decode, 70 peak, prefill only about 130 tok/s. Second-hand (a social post dated 20 Dec relayed by a blog; Strata version and RAM not named). — [vramcalculator](https://vramcalculator.com/qwen-4-35b-6gb-1660-ti-and-780m/)
3. RTX 2060 6 GB community leaderboard: 16 runs, best 49.7 tok/s, median 47.6 as stated by the page (its list reaches down to 13.2), 64K context, IQ3_XXS GSQ-RCO, tool "llama.cpp PolyStrata 0.1.66" (not plain llama.cpp; nature of that build not verified), 15 Dec 2026. — [llm-bench.io](https://llm-bench.io/benchmarks/cmxoahozp032l01oxdyrosdip)
4. Expert cache + CPU computes most misses (ik_llama.cpp + Turing patch, GTX 1660 SUPER, Ryzen 5 5600X, IQ4_XS, 512 tokens warm): no cache 23.24; 2 GiB cache cpu-share 0 = 29.15 (+25 %); cpu-share 0.92 = 41.81 (+80 %). Depends on CPU and RAM speed. — [qwen4-turing-lab](https://github.com/luisfelrib/qwen4-turing-lab)
5. DFlash2 + ngram, patched llama.cpp, GTX 1060 6 GB: unpatched balanced 25.5 tok/s (16K, MTP-1) vs "fast" preset 40.36; 262K: 17-20 vs 35-38 (short chat). Combined effect of several changes, not DFlash alone. Code editing with long n-gram drafts peaked 64.27. — [cloudwithax/qwen4-6gb](https://github.com/cloudwithax/qwen4-6gb)
6. Bantam (llama.cpp + 6 patches), GTX 1660 SUPER: UD-IQ2_XXS 40 tok/s, UD-IQ2_M 34 (16K, short prompts); 256K with 213K filled: 24.6. Expert cache instead of layer offload about +15 %; expert prefetch about +5 %. Did NOT help: MTP (20-30 % slower), n-gram (within ±2 %), quantized KV. 6 instead of 8 experts: 14 % faster but quality loss. — [Bantam README](https://github.com/mohamed-rabee3/bantam)
7. llama.cpp PR "moe-cache lookup within the graph" (opened 7 Dec, open at the stored copy of 8 Dec): on big GPUs +13 to +26 % decode (RTX 5090, a Qwen3.6-35B), only 3-6 % on RTX PRO 6000. No number for 6 GB cards. Not usable with a CPU share; needs pinned memory. — [llama.cpp PR #33963](https://github.com/ggml-org/llama.cpp/pull/33963)
8. Two GPUs, `-sm tensor` in the llama-tq fork vs upstream, 2x RTX 2060 **12 GB**, IQ4_XS, 32K: upstream 61.0, llama-tq 73.6, Strata 72.9 tok/s (+20-29 %). With MTP on code: 84.8 / 107.1 / 106.8; with MTP on German prose decode got slower for upstream and llama-tq. All experts fit in VRAM here (24 GB), unlike 2x6 GB. — [llama-tq benchmarks](https://llama-tq.com/docs/benchmarks)

Other facts:
- Strata states that a multi-GPU layer split can add capacity without adding speed; faster card is "Main". Multi-GPU needs cards of the same make (both NVIDIA is fine). — [Strata MULTI_GPU.md](https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md)
- Strata is MIT licensed and documents Turing (sm_75) support for DFlash2 on NVIDIA. — [Strata README](https://github.com/Niko1221/Strata), [Strata QWEN4_35B.md](https://github.com/Niko1221/Strata/blob/main/docs/QWEN4_35B.md)
- Turing problems have been reported: engine hang on RTX 2060 12 GB with engine 0.1.30 (Sept/Oct, older model); the fix list of 0.1.32 names #331. — [Strata issue #331](https://github.com/Niko1221/Strata/issues/331)
- Speculative decoding is mixed on small cards: MTP slower in Bantam and Strata-6GB; DFlash2 on an RTX 3090 gave +14 % on code and -11 % on prose. — [Bantam](https://github.com/mohamed-rabee3/bantam), [qwen4-3090](https://github.com/feveromo/qwen4-3090)
- Project status (local files, README.md): TritFabric Linux has never run on a real GPU; its estimate for 2060+1660 newer engine + MTP is 37-47 tok/s fresh, 30-38 full 256K window. Its `tune` tries the CPU share and DFlash2, which are not in the estimate.

### Inferences
- For the user's pair, the cheapest test order is: (1) Bantam/ik_llama-style CPU share and DFlash2 via `scripts/bantam.sh tune`; (2) try Strata on the RTX 2060 alone, then with both cards. A range of roughly 50-70 tok/s with Strata looks plausible from items 1-3, but this is an extrapolation from other cards, not a measurement.
- A drastic gain (2x over the 35-47 estimate) is not established for this hardware by any source.
- With Strata the FPGAs have no role for this model unless an FPGA backend were written for it.
- Speedups of items 4, 5, 6 do not multiply: they compete for the same VRAM and the same expert-miss bottleneck.

### Gaps
- No measurement found for RTX 2060 6 GB + GTX 1660 6 GB together, in any engine.
- A Reddit post on two GTX 1660 Supers with Strata ([link](https://www.reddit.com/r/LocalLLM/comments/1yj9tdn/two_gtx_1660_supers_64_gb_ram_and_strata_what/)) could not be read (site not supported by the fetch tool); snippet only mentions a first 5-7 tok/s setup.
- Bantam fork lab notebook (BenediktChlopik/bantam) not read (fetch rate limit, two tries).
- ktransformers: nothing found for Qwen4-35B on 6 GB; vLLM day-0 support exists ([vLLM blog](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)) but no 6 GB numbers were found (blog not read).
- EAGLE: no result found for this model on small cards.
- Quality differences between Strata packs and llama.cpp output were not checked for IQ3 on 6 GB.

## Reported tok/s on similar cards

### Takeaway
6 GB cards: about 25 tok/s plain, 40 tok/s well tuned in llama.cpp derivatives, about 50-60+ with Strata. 12 GB cards: about 60 without drafting.

### Cited Findings
- GTX 1060 6 GB: 25.5 unpatched, 40.36 patched+DFlash2 (16K) — [cloudwithax](https://github.com/cloudwithax/qwen4-6gb)
- GTX 1660 SUPER: 40 (IQ2_XXS) — [Bantam](https://github.com/mohamed-rabee3/bantam); 41.8 (IQ4_XS, ik_llama.cpp, short) — [turing-lab](https://github.com/luisfelrib/qwen4-turing-lab)
- GTX 1660 Ti: ~58 (Strata, second-hand) — [vramcalculator](https://vramcalculator.com/qwen-4-35b-6gb-1660-ti-and-780m/)
- RTX 2060 6 GB: up to 49.7 — [llm-bench.io](https://llm-bench.io/benchmarks/cmxoahozp032l01oxdyrosdip)
- RTX 2060 12 GB, one card, IQ2_XXS, 32K: upstream llama.cpp 59.0 (story), 59.2 (code), no drafting — [llama-tq benchmarks](https://llama-tq.com/docs/benchmarks)
- RTX 2060 12 GB, llama-tq fork with quantized KV: 60 (32K), 39 (256K) — [llama-tq models](https://llama-tq.com/docs/models)
- 2x RTX 2060 12 GB: 61 upstream, ~73 llama-tq/Strata, ~107 with MTP on code — [llama-tq benchmarks](https://llama-tq.com/docs/benchmarks)

### Inferences
- VRAM capacity (12 vs 6 GB) matters much: the same 2060 chip with 12 GB reaches ~59 tok/s in unpatched llama.cpp.

### Gaps
- Sources use different quants, context, prompts and sampling; no like-for-like comparison exists.

## Would a small upgrade (used 12-24 GB GPU) beat everything?

### Takeaway
A used RTX 3090 (asking median about 925 EUR) is in another class (about 150-310 tok/s reported) and beats any tuning of the 6 GB pair and the FPGAs. A used RTX 3060 (about 325 EUR asking) is a modest step; no measurement of Qwen4 on a desktop 3060 12 GB was verified here.

### Cited Findings
- RTX 3090, patched llama.cpp + MTP: 313.5 code / 230.5 prose tok/s; stock llama.cpp 207.5 / 154.7; at ~250K: 248/179 vs 144/104. — [feveromo/qwen4-3090](https://github.com/feveromo/qwen4-3090)
- RTX 3090 on llm-bench.io: runs of 252-257 tok/s (IQ3_XXS) — [llm-bench.io](https://llm-bench.io/benchmarks/cmxoahozp032l01oxdyrosdip)
- Used RTX 3090, Germany/Austria asking prices: median 925 EUR, usual range 664-1,294 EUR, 112 ads over 90 days, as of 24.12.2026. — [meindealradar 3090](https://meindealradar.de/was-kostet/geforce-rtx-3090)
- US contrast: cheapest used eBay offer 1,375 USD, median asking 1,924 USD (23.12.2026); this is far above the German asking prices, so check real offers. — [gpudojo](https://gpudojo.com/rtx-3090)
- Used RTX 3060 (all VRAM variants, not only 12 GB): median 325 EUR, mostly 250-399 EUR, 680 ads, 24.12.2026. — [meindealradar 3060](https://meindealradar.de/was-kostet/geforce-rtx-3060)

### Inferences
- A 3060 12 GB next to the 2060 would give 18 GB; on the llama-tq 2060 12 GB numbers, a single 12 GB card of that class should reach roughly 50-60 tok/s without drafting. Make sure to buy the 12 GB model (8 GB variants exist).
- A 3090 is the only option found that raises tok/s by a multiple (about 4-6x over the project's 35-47 estimate, more on code). It needs a suitable PSU and slot; FPGAs would then be pointless for speed.

### Gaps
- No verified Qwen4 tok/s for a desktop RTX 3060 12 GB (only a YouTube title).
- No price checked for other 16 GB cards (4060 Ti 16 GB, 5060 Ti) or for 12 GB-only 3060 listings.
