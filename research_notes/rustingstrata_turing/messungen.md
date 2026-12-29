# Measurements and settings: Qwen4-35B-A3B on GTX 16 and RTX 20 cards with 6-8 GB

State: 27 December 2026. Labels: **measured** = the source publishes its own measurement; **claimed** = stated without method, or seen only in a search excerpt; **inferred** = our conclusion.
Reddit pages could not be opened (Firecrawl does not support the site, and it was not worked around). Everything from Reddit below is a **search excerpt only**: the linked page was not read, and numbers may be mixed up between posts.
"Local 1.9.0" = `/home/claude/bun-engine/third_party/rustingstrata` (Cargo.toml: 1.9.0).

## What did nicoloproietti/qwen4-gtx1660 do, and what transfers to UD-IQ3_XXS at 256K?

### Takeaway
Most of the prompt gain came from changing the engine (89 to about 550 tok/s): RustingStrata has a path for cards without tensor cores. Most of the writing gain came from freeing VRAM for experts (KV cache in RAM, chunk 2048 instead of 4096). It ran a smaller file (GSQ-RCO IQ2_S) with a 128K window. The 73 tok/s belongs to **Strata** on a file rewrite, not to RustingStrata.

### Cited Findings

Setup (all from the [README](https://github.com/nicoloproietti/qwen4-gtx1660), [serve.sh](https://github.com/nicoloproietti/qwen4-gtx1660/blob/main/rustingstrata/serve.sh), [router.conf](https://github.com/nicoloproietti/qwen4-gtx1660/blob/main/rustingstrata/router.conf)):
- GTX 1660 SUPER 6 GB, PCIe 3.0 x16, i5-10400 (6C/12T), 2x8 GB DDR4-3200, Debian 13 headless, RustingStrata 1.8.6.
- Flags: `gpu, ctx 131072, kv q4, chunk 2048, tail-skip 6, cache-ram 6144`; `mtp 1` from calibration (stock model) or set by hand (uncensored model).
- Environment: `STRATA_KV_HOST=all STRATA_ADAPT_EVERY=4 STRATA_ADAPT_SWAPS=16`.

Measured by the author, 128K window, q4 KV, warm model, tok/s ([README](https://github.com/nicoloproietti/qwen4-gtx1660)):

| Configuration | Prose | File rewrite | Long context | Prompt (about 4K tokens) |
|---|--:|--:|--:|--:|
| calibrated: chunk 4096, MTP 1 | 47 | 45 | 44 | ~580 |
| + `--chunk 2048` | 53 | 50 | 50 | ~550 |
| + `--fast-cpu` | 54 | 50 | 49 | ~520 |
| + `--tail-skip 6` (approximate) | 57 | 55 | 56 | ~525 |
| KV cache in VRAM instead of RAM | 41 | 44 | 38 | ~580 |
| `--spec-type ngram-mod` (turns MTP off) | 36 | 43 | - | ~600 |

- Chunk 4096 to 2048: prompt buffer 1142 to 611 MB, experts on the card 1787 to 2378, writing +13 %, reading -5 % (measured) - [README](https://github.com/nicoloproietti/qwen4-gtx1660)
- `STRATA_ADAPT_EVERY=4 STRATA_ADAPT_SWAPS=16`: 51.4 against 50.0 tok/s (six requests each); 50.8 against about 47.4 on the first request after a start (measured) - [README](https://github.com/nicoloproietti/qwen4-gtx1660)
- `--tail-skip 6`: about +8 % (stock model), +12 % (uncensored). Answers change; quality cost not measured - [README](https://github.com/nicoloproietti/qwen4-gtx1660)
- `--vram-margin` as a hard floor made long prompts fail: 128 on a 6.9K prompt, and 320 with `ngram-mod` (measured) - [README](https://github.com/nicoloproietti/qwen4-gtx1660)
- A local build with `target-cpu=native` was **22 % slower** than `x86-64-v3` on the i5-10400 (measured by the author, one CPU) - [README](https://github.com/nicoloproietti/qwen4-gtx1660)
- No gain: `STRATA_RPW_*`, `STRATA_GEMV_BLOCK`, `STRATA_MOE_PREFETCH`, `STRATA_HA_NO_STAGE`; `--chunk dynamic` was worse (1,372 experts, 40-45 tok/s); power limit 125 to 135 W gave nothing, the card draws about 110 W - [README](https://github.com/nicoloproietti/qwen4-gtx1660)
- Why Strata was slow at reading there: 65 W draw at 100 % load, 4 % memory load; the tensor-core path runs on a card without tensor cores - [README](https://github.com/nicoloproietti/qwen4-gtx1660)
- The engine change behind it: the CUDA-core path doubled reading on a 1660 SUPER, 103 to 214 tok/s at 4K and 88 to 162 at 16K (Qwen3.6 UD-Q2_K_XL, 1200 MHz). Writing unchanged. It is on by itself for GTX 16 - [PR 134](https://github.com/RustingStudio/RustingStrata/pull/134)

Closest published match to our 256K window: [RustingStrata USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md), read in local 1.9.0. GTX 1660 SUPER at 1300 MHz, Ryzen 7 5700X, 32 GB DDR4-3000, UD-IQ2_XXS, `--ctx 262144 --kv q4` (measured):

| Setting | Experts in VRAM | Writes | Writes after 28K | Reads the 28K prompt |
|---|--:|--:|--:|--:|
| cache in VRAM | 333 | 37.6 | 34.3 | 315 |
| `STRATA_KV_HOST=all` | 1825 | 42.7 | 38.1 | 321 |
| same + `--chunk 2048` | 2453 | 44.3 | 40.0 | 311 |

### Inferences
- **Transfers directly:** KV cache in RAM (our launcher already sets it), expert adaptation every 4 tokens, MTP 1 as a candidate, no forced VRAM margin for long prompts.
- **Chunk size needs its own test.** Our launcher starts at `--chunk 512`; the repository used 2048 at 128K. Going up should cost experts and may speed up reading. The published step is only 4096 against 2048, so nothing is known about 512 against 2048 here.
- **The speed does not transfer one to one.** UD-IQ3_XXS has bigger experts, so fewer fit in VRAM and more bytes per token come from RAM.
- Local 1.9.0, checked in the source: every setting named above exists. `--fast-cpu` does nothing together with `--gpu` (`src/main.rs` line 1174: `self.fast_cpu && !self.gpu`), so the 54 against 53 above is probably noise (checked in 1.9.0, not in 1.8.6).

What `scripts/launchers/rusting_tune.py` does with these settings (read in the source, not run):

| Setting | Tuner today | Suggestion (inferred) |
|---|---|---|
| `--chunk` 1024, 2048, 4096, dynamic | tried | keep |
| `--mtp` 1-3, `ngram-mod`, `--ple-rows disk`, `--pin`, `--threads` | tried | keep |
| `--tail-skip 6` | **not tried** | add as "changes the answers", offer only |
| `--kv q4` | only late behind the long prompt, offer only | try early: frees RAM, which matters with 16 GB |
| `STRATA_GEMM_FMA=1` | **not tried** | RTX 2060 only, see next section |
| build with `x86-64-v3` | **not tried**; `rusting build` uses the engine's `target-cpu=native` | build both, compare |
| `STRATA_ADAPT_EVERY=16` | tried as "half as often" | same as the `serve` default (16 tokens, 16 swaps, `src/gpu_model.rs` 6063-6064): a wasted try |
| `STRATA_ADAPT_EVERY=4` | tried as "twice as often" | really four times as often; label wrong, value good |
| `--fast-cpu` | tried | no effect with `--gpu`: remove |

### Gaps
- No run of this repository with UD-IQ3_XXS or 256K. Its RAM use is not broken down.
- The Linux page cache behaviour of UD-IQ3_XXS with 16 GB is not covered: IQ2_S (13.4 GB file) nearly fits, UD-IQ3_XXS does not.

## What do users report for these cards, and are there RTX 2060 numbers?

### Takeaway
Yes, there are RTX 2060 numbers, but none with RustingStrata. PolyStrata reaches 46.5-49.7 tok/s with GSQ-RCO IQ3_XXS at 64K in most of 16 runs. For the GTX 1660 the only UD-IQ3_XXS result at 256K remains gredo11dev's (28-32 writing, 343-366 reading).

### Cited Findings

| Card | RAM, CPU, OS | Engine | File | Window | Key settings | Writes | Reads (prompt length) | Status, source |
|---|---|---|---|---|---|--:|--:|---|
| GTX 1660 | 31 GiB, Ryzen 5 2600, Unraid, SATA SSD | RustingStrata 1.9.0 | UD-IQ3_XXS | 256K | `--kv q8 --kv-host all --chunk 512` | 28-32 | 343-366 (5.6K-22.5K) | measured by a user, [issue 23](https://github.com/BenediktChlopik/bun-engine/issues/23), via our README |
| same | same | Strata, our build | UD-IQ3_XXS | 256K | 8,192 tokens of the window on the card | 33.4 | 368 (few thousand) | one run, [issue 31](https://github.com/BenediktChlopik/bun-engine/issues/31), via our README |
| GTX 1660 SUPER | 16 GB, i5-10400, Debian 13 | RustingStrata 1.8.6 | GSQ-RCO IQ2_S | 128K | see above | 50-53 (55-57 with tail-skip) | ~525-550 (4K) | measured, [repo](https://github.com/nicoloproietti/qwen4-gtx1660) |
| same | same | Strata 0.1.83 | GSQ-RCO IQ2_S | not checked | MTP, `--spec 2` | 54 prose, 73 rewrite | 89 (4K) | measured, [repo](https://github.com/nicoloproietti/qwen4-gtx1660) |
| GTX 1660 SUPER, 1300 MHz | 32 GB DDR4-3000, 5700X | RustingStrata | UD-IQ2_XXS | 256K | `--kv q4`, KV in RAM, chunk 2048 | 44.3; 40.0 after 28K | 311 (28K) | measured, [USAGE](https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md) |
| same PC (clock not given) | same | RustingStrata | UD-IQ2_XXS | 64K | `--kv q8 --chunk 2048 --mtp 1`, n-gram table in RAM | 60.5; 51.3 after 28K | 424 (28K) | measured, [USAGE](https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md) |
| GTX 1660 SUPER, 125 W | - | RustingStrata 1.8.2 | UD-IQ2_XXS | - | `--mtp 0` to `--mtp 1` | 46.8 to 54.1 | - | measured, [SUPPORTED_GPUS](https://github.com/RustingStudio/RustingStrata/blob/main/docs/SUPPORTED_GPUS.md) |
| GTX 1660 | 31 GiB, Ryzen 5 3350G, Mint | llama.cpp | UD-IQ2_XXS | 100K | `--n-cpu-moe 36 -ub 2048 -t 4 -tb 8`, KV q8 | 20.4 | 237-240 (3K) | measured, [repo](https://github.com/MarcelGFranca/qwen4-1660-super) |
| GTX 1660 Ti Max-Q | 16 GB, i7-9750H, Win 11 | llama.cpp | Q3_K_M "slim", 13.6 + 10.7 GB | 64K | `--n-cpu-moe 31`, KV q8, `--cache-ram 1024` | ~20 | - | claimed on the [model card](https://huggingface.co/teragron/Qwen4-35B-A3B-Heretic-LowVRAM-Laptop-GGUF) |
| GTX 1660 Ti | - | RustingStrata named | - | 128K | - | ~36 or ~58 (excerpts disagree) | ~650 (4K) | excerpt only, [Reddit](https://www.reddit.com/r/llamacpp/comments/1ypv2zj/qwen435ba3b_on_a_gtx_1660_ti_6gb_at_128k_context/) |
| GTX 1660 Ti Mobile | 16 GB, Windows | unclear | IQ3_XXS | - | - | unclear | probably 184-203 | excerpt only, [Reddit](https://www.reddit.com/r/LocalLLM/comments/1yntvap/qwen435ba3b_iq3_xxs_on_a_gtx_1660_ti_mobile_6_gb/) |
| **RTX 2060 6 GB** | not shown | PolyStrata 0.1.66 | GSQ-RCO IQ3_XXS | 64K | thinking on, effort low | 49.7 best; median 47.6 of 16 runs (13.2-49.7) | 331 | measured, [llm-bench](https://llm-bench.io/benchmarks/cmxoahozp032l01oxdyrosdip) |
| **RTX 2060 6 GB**, x16 | 48 GB, i7-8700K, Win 11 | PolyStrata 0.2.20-poly.16 | UD-IQ4_XS (Swift) | 64K | KV q8, MTP window 4, 8 CPU workers | 70.3 (159-token prompt); 36.5 (3K) | 546 (3K) | measured, [PolyStrata](https://github.com/vecszn/polystrata/blob/4acbf952541566546e4dade5680cec92a045c7c8/docs/bench-results/2026-12-19-rtx2060-windows/README.md) |
| same, `--vram-physical` | same | same | same | 64K | fills the card to 95 MiB free | 76.6-76.9; **7.5-8.2** (3K) | 404-408 (3K), 667 (41K) | measured, same page |
| two RTX 2060 | same | same | same | 64K | layers split 25/15 | 78.7; 59.5 (3K) | 397 (3K), 729 (41K) | measured, same page |
| **RTX 2060 6 GB** laptop | 16 GB | llama.cpp | 2-bit | 8K | - | ~30 (Strata Compact: 7) | - | excerpt only, [Reddit](https://www.reddit.com/r/LocalLLM/comments/1ypyvfv/qwen4_35b_a3b_on_a_6gb16gb_laptop_7_toks_on/) |
| RTX 2070 8 GB | - | qwen4-cuda | UD-IQ2_XS + DFlash2 | - | 44 % of the experts in VRAM | 115.5; 65.0 without drafts | - | second-hand, [benchmark matrix](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks), project: [qwen4-cuda](https://github.com/suzuenhasa/qwen4-cuda) |

- Facebook groups have posts about a GTX 1660 Super ([1](https://www.facebook.com/groups/vibecodinglife/posts/2220114715243720/), [2](https://www.facebook.com/groups/1280677296824475/posts/1472498010975735/)); the search showed no usable numbers, and they were not opened.
- RTX 20 cards keep the `m16n8k8` tensor-core path in RustingStrata; `STRATA_GEMM_FMA` forces the CUDA-core path on any sm_75 card - [PR 134](https://github.com/RustingStudio/RustingStrata/pull/134)

Which single change brought what:

| Change | Gain | Card, source |
|---|---|---|
| CUDA-core path instead of tensor-core path | reading x2.1 at 4K, x1.8 at 16K | 1660 SUPER, [PR 134](https://github.com/RustingStudio/RustingStrata/pull/134) |
| KV cache to RAM at 256K | writing +14 %, +11 % after 28K; reading +2 % | 1660 SUPER, [USAGE](https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md) |
| chunk 4096 to 2048 | writing +4 % (256K, IQ2_XXS) to +13 % (128K, IQ2_S); reading -3 to -5 % | USAGE and [repo](https://github.com/nicoloproietti/qwen4-gtx1660) |
| `--mtp 1` | writing +16 % (UD-IQ2_XXS); next to nothing for gredo11dev (UD-IQ3_XXS) | [SUPPORTED_GPUS](https://github.com/RustingStudio/RustingStrata/blob/main/docs/SUPPORTED_GPUS.md), [issue 23](https://github.com/BenediktChlopik/bun-engine/issues/23) |
| `--tail-skip 6` | writing +6 to +12 %; on Qwen3.6 the most likely token changed at 5 % of positions | USAGE, [repo](https://github.com/nicoloproietti/qwen4-gtx1660) |
| adaptation every 4 tokens | writing +3 %, +7 % on the first request | [repo](https://github.com/nicoloproietti/qwen4-gtx1660) |

System-level tuning:
- **RAM speed:** llama.cpp on the GTX 1660 used about 3.2 of 8 threads; the author names memory bandwidth as the limit, and `-t 8` did not help - [repo](https://github.com/MarcelGFranca/qwen4-1660-super). No test with different RAM clocks was found.
- **Threads:** 6 beat 12 on a 6-core Ryzen, says a source comment; the default is one per physical core (local 1.9.0, `src/main.rs` 1170-1172).
- **Huge pages:** `STRATA_HUGEPAGE=1` slowed writing from 115 to 69-78 tok/s when the model was larger than RAM. A KV cache in RAM asks for 2 MB pages by itself; without them CPU attention loses about 30 % - [USAGE](https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md). Qwen4's sparse attention runs on the GPU, so this should matter little here (inferred).
- **Power and clocks:** 135 instead of 125 W gave nothing - [repo](https://github.com/nicoloproietti/qwen4-gtx1660). Reading followed the core clock on the old path: 102.8 tok/s at 1200 MHz, 129.5 at 1530 - [PR 134](https://github.com/RustingStudio/RustingStrata/pull/134)
- **SSD:** n-gram table read from a PCIe 4.0 NVMe instead of RAM: reading -6 % (400 against 424), writing -2 to -3 % - [USAGE](https://github.com/RustingStudio/RustingStrata/blob/main/docs/USAGE.md). So `--ple-rows disk` is a cheap way to save up to 11.5 GB of page cache with 16 GB of RAM.
- **PCIe:** RTX 2060 at x4 instead of x16 read 106 instead of 404 tok/s (3K prompt). The authors say PCIe is not isolated as the cause - [PolyStrata](https://github.com/vecszn/polystrata/blob/4acbf952541566546e4dade5680cec92a045c7c8/docs/bench-results/2026-12-19-rtx2060-windows/README.md)
- **Do not fill the card completely:** 95 MiB free against 893 MiB cost a factor of 4.9 after a 3K prompt on Windows - same page.

### Inferences
- The Reddit figures for the 1660 Ti Mobile look like prompt speeds: 184.09 tok/s x 22.79 s is about 4,200 tokens, 202.60 x 41.13 s about 8,300.
- **RTX 2060 with RustingStrata, worth one test:** `STRATA_GEMM_FMA=1`. In local 1.9.0 it switches on the CUDA-core path and with it the integer (`__dp4a`) prompt kernels, which RTX 20 cards otherwise do not get (`src/cuda/mod.rs` 1025-1036). It can also be slower, because it gives up the tensor cores. Nobody has published this test.
- The goal of 30 writing and 300 reading is realistic on a GTX 1660 with 31 GiB of RAM. With 16 GB it is shown only for the smaller IQ2_S file.

### Gaps
- No RustingStrata number for any RTX 2060, 2070 or 2080 with Qwen4 was found.
- No full 256K prompt on any of these cards.
- Reddit threads, comments and Facebook posts were not read. No usable measurement for these cards turned up on YouTube or in Hugging Face discussions; no discussion page was opened.

## How do UD-IQ2_XXS, IQ2_S, UD-IQ3_XXS and GSQ files compare on 6 GB?

### Takeaway
No source compares them on the same 6 GB PC. By size and published quality, **GSQ-RCO IQ3_XXS** is the most interesting alternative to UD-IQ3_XXS for 16 GB of RAM: 14.0 instead of 17.2 GB of weights, and its makers report no loss on five benchmarks.

### Cited Findings

| File | Weights without n-gram table | Quality | Source |
|---|--:|---|---|
| UD-IQ2_XXS | 11.9 GB | accuracy 93.6 %, same top token 84.0 %, KLD 0.194 | [matrix](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks) |
| UD-IQ2_S | 14.0 GB | 94.7 %, 86.8 %, 0.131 | same |
| UD-IQ3_XXS | 17.2 GB | 94.8 %, 90.0 %, 0.076 | same |
| GSQ-RCO IQ2_S | 11.88 GB | 95.3 % of the original's task average | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| GSQ-RCO IQ3_XXS | 14.03 GB | 100.2 % (within the noise) | same |

- The UD and GSQ quality columns use different tests and cannot be compared with each other.
- Independent check (15 files, 12.6M tokens each): at the same size most files are about equally close to the original; below 16 GB they drift away quickly, more on prose than on code - [Kaitchup](https://kaitchup.substack.com/p/qwen4-35b-a3b-gguf-vram-requirements-comparison). This tempers the makers' 100.2 %.
- An update there says some of the smallest files wrote up to three times as many tokens as the original, so a faster file can still take longer per answer - same page.
- The GSQ set's n-gram table is 41 GB (BF16) in nicoloproietti's setup - [repo](https://github.com/nicoloproietti/qwen4-gtx1660). The UD files carry an 11.5 GB table - [matrix](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks).

### Inferences
- Speeds on GTX 1660-class cards with RustingStrata, on **different PCs and settings**: UD-IQ2_XXS 44 (256K), GSQ IQ2_S 50-53 (128K), UD-IQ3_XXS 28-32 (256K). Smaller files are likely faster, but the size of the effect cannot be read from this.
- GSQ IQ3_XXS needs about 15.5 GB ([file size](https://whichllm.app/models/Qwen/Qwen4-35B-A3B)) + 41 GB = 56.5 GB of disk. The target PC has about 60 GB free, so it barely fits, and not next to UD-IQ3_XXS.
- With 16 GB of RAM: 17.2 GB of weights less what sits in 6 GB of VRAM leaves little or no room for the system; 14.0 GB is more comfortable.

### Gaps
- Not tested: GSQ-RCO IQ3_XXS in RustingStrata on any 6 GB card.
- Unknown: whether the GSQ main file runs with the smaller 11.5 GB table of the UD files.
