# Engine news, December 2026: what is new since the pinned versions for Qwen4-35B-A3B on a GTX 1660 or RTX 2060 (6 GB, 16 GB RAM)

## Reading guide

### Takeaway
Very little is new since the pins that would speed up a 6 GB Turing card. The one new piece worth a look is an expert store in 64 MB segments in RustingStrata's main branch (28 December, off by default, no speed published). Everything else is either already in the pins, for other hardware, or a setting the project does not try yet.

### Cited Findings
How each source was read:
- **(git)** = read in the copies of the engines that already lie in `/home/claude/bun-engine/third_party` (nothing was fetched, built or run). The links name the same commit on GitHub; those GitHub pages were not opened.
- **(page)** = opened with WebFetch. The tool often serves a stored copy, so the copy's date is given.
- **(search)** = only seen as a title in search results, not opened.

State of the local copies, which sets how far "new" reaches:

| Engine | Pinned | Newest commit seen | Copy from |
|---|---|---|---|
| RustingStrata | `5090dc56` (1.9.1, 27 Dec) | `6204c2ed` (main, 28 Dec; Cargo.toml still says 1.9.1) | 28 Dec, 20:59 |
| Strata | `464a7bd` (0.2.44, 25 Dec) | `464a7bd` was still the tip of main | 27 Dec, 21:33 |
| llama.cpp | `fb89eb95` (b13791, 29 Dec) | `4ce0974`, one commit later, OpenCL on Intel only | 29 Dec, 00:43 |

### Inferences
- The pins are 0 to 2 days behind upstream. Most December work is therefore already inside them.

### Gaps
- GitHub refused the pull request list and the commit list of RustingStrata (robots rule). They were not read by another way. So **open pull requests opened or changed after 28 December are not covered.** The project's notes of 28 December cover 412 pull requests and 192 forks: `research_notes/rustingstrata_three_cards/03-upstream-and-forks.md`.
- The release pages that WebFetch returned were old copies (RustingStrata 4 Nov, Strata 5 Oct) and show nothing of December. Whether a release came out on 28 or 29 December is **not verified**.
- 13 web calls were made; the brief allowed 12.

## RustingStrata: what is new after 1.9.1

### Takeaway
Main moved by 90 files in one day, but mostly for AMD, Intel, DeepSeek, Mellum and dense models. For our cards only the segmented expert store matters, and it is a candidate to test, not a proven gain. There is no new kernel for sm_75 in Qwen4's path and none for 3-bit experts on AVX2.

### Cited Findings
Size of the change: 90 files, 21,293 lines added, 1,251 removed between the pin and `6204c2ed` — [compare, (git)](https://github.com/RustingStudio/RustingStrata/compare/5090dc56...6204c2ed). Licence of all of it: RustingStrata License 1.0 (use, change and share allowed with credit) — [LICENSE.md (git)](https://github.com/RustingStudio/RustingStrata/blob/6204c2edd0159ebd983fb3fbc692f23f9556945d/LICENSE.md)

| New in main | What it does | Measured | For our cards? | Already here? |
|---|---|---|---|---|
| **Segmented expert store**, `STRATA_EXPERT_ADDRESSING=indirect`, `STRATA_EXPERT_SEGMENT_MB` (64 by default, 1 to 512) — [expert_cache.rs, indirect.rs (git)](https://github.com/RustingStudio/RustingStrata/blob/6204c2edd0159ebd983fb3fbc692f23f9556945d/src/expert_cache/indirect.rs) | the experts on the card lie in many small buffers, found through an address table. When the store shrinks or grows, only the difference moves. The default way rebuilds the whole store | nothing in the source or docs | **yes, CUDA kernels are changed for it.** Off by default | no. The notes of 28 Dec list its pull requests (525, 670) as open, without a CUDA run of the current version |
| **Dense layers streamed**, `--resident-layers N`, `--weight-stream sync\|async` — [dense_stream.rs (git)](https://github.com/RustingStudio/RustingStrata/blob/6204c2edd0159ebd983fb3fbc692f23f9556945d/src/gpu_model/dense_stream.rs) | only N layers' dense weights stay on the card, the rest comes from RAM each step, so more experts fit | none in main. From the project's notes: an RTX 4070 Laptop 8 GB fell from about 36 tok/s (all layers on the card) to 6-10 (20 layers) — [PR 472](https://github.com/RustingStudio/RustingStrata/pull/472#issuecomment-7864701002) (their reading of 28 Dec) | **no, slower** | rejected in the notes; now merged |
| **K-quant kernels with FMA**, `STRATA_KQUANT_FMA=1` — [kquant_fma.rs (git)](https://github.com/RustingStudio/RustingStrata/blob/6204c2edd0159ebd983fb3fbc692f23f9556945d/src/cpu_moe/kquant_fma.rs) | sums Q4_K and Q6_K rows on AVX2 in llama.cpp's order. Its purpose is equal rounding, not speed. Code from llama.cpp (MIT) | none | **no**: only Q4_K and Q6_K, our experts are IQ3_XXS and IQ3_S | not needed; patch 12 covers IQ3 |
| 16-bit window and flash attention for the CPU-only path (`--kv f16`, `STRATA_CPU_FLASH_ATTN`) — [USAGE.md (git)](https://github.com/RustingStudio/RustingStrata/blob/6204c2edd0159ebd983fb3fbc692f23f9556945d/docs/USAGE.md) | halves the window in RAM without a GPU | none | no | not needed |
| Faster prompts for AMD RDNA2 (`STRATA_HIP_RDNA2=1`) and NemoChonk on HIP (207 → 1,373 tok/s on an RX 9070 XT) — [HIP.md, MODELS.md (git)](https://github.com/RustingStudio/RustingStrata/blob/6204c2edd0159ebd983fb3fbc692f23f9556945d/docs/HIP.md) | other cards, other model | as stated | no | no |
| Prompt cache on disk checks window type, adapter and model header; expert store refuses to run after a failed resize — [gpu_model.rs (git)](https://github.com/RustingStudio/RustingStrata/blob/6204c2edd0159ebd983fb3fbc692f23f9556945d/src/gpu_model.rs) | safety, not speed | - | small | patch 37 has its own shelf |

- The changes to the CUDA kernel file concern the address table, zeros for a query without keys, and AMD-only code. No new sm_75 kernel — [kernels.cu (git)](https://github.com/RustingStudio/RustingStrata/blob/6204c2edd0159ebd983fb3fbc692f23f9556945d/src/cuda/kernels.cu)
- **Fork not yet in the project's lists: [RustyStrata](https://github.com/codename-zen/RustyStrata) (page, copy of 27 Dec).** Based on 1.8.8, RustingStrata License 1.0. Numbers of 24 December on an RX 9070 XT 16 GB, Vulkan, 32 GB RAM, Windows, GSQ-RCO IQ3_S, 256K: 104 tok/s for stories, 124 for code, 219 for edits.
  - First token behind a 60,000-token prompt after 22.4 instead of 50.9 s, by reading only the needed parts of the window (Vulkan).
  - Window in RAM, more experts on the card: writes 13 to 31 % faster.
  - Drafts copied from the text ("copy drafts"): edits and quotes 26 to 38 % faster at temperature 1.0.
  - It has a profile for 8 GB cards with 16 GB of RAM, but no figures for it, none for NVIDIA and none for 6 GB.

### Inferences
- **Where the segmented store could help:** `--chunk dynamic` with patch 16 lends the experts' room to a prompt and refills it afterwards. If that refill rebuilds more than was lent, moving only the difference shortens the pause before the first word. The bus cost is largest on a 6 GB card, because it reads prompts in 2,048 to 4,096 tokens. In 1.9.1 `resize` does empty the whole store and fill it again ([expert_cache.rs L400-L414, (git)](https://github.com/RustingStudio/RustingStrata/blob/5090dc56fc3c2c7c2618be8ec08003255ce6c7ca/src/expert_cache.rs#L400-L414)); whether patch 16 goes through it every time was not traced. No number exists.
- **Cost of taking it:** upstream changed `expert_cache.rs`, `gpu_model.rs`, `prefill.rs`, `backend.rs` and the CUDA files. 39 of our 48 patches touch at least one of these files, so a move to main means porting most patches. Waiting for a release (1.9.2) is cheaper than following main now.
- RustyStrata's three ideas are here already in another form: window in RAM (`--kv-host all`), reading chosen blocks (`STRATA_CUDA_QSA_GATHER`, patch 32), drafts from the text (`--bridge`, `--specfit`).

### Gaps
- Speed of the segmented store on any NVIDIA card: nothing found.
- Which of the fork's copy-draft rules differ from RustingStrata's own word-sequence drafts was not read.

## Strata: what is new since 25 December

### Takeaway
Nothing found. Main still stood at our pin on 27 December. What is left are switches inside the pinned version that `strata tune` does not try.

### Cited Findings
- On 27 December, 21:33, the tip of main was the pinned commit `464a7bd` (25 Dec) — [commit (git)](https://github.com/Niko1221/strata/commit/464a7bde8c67caf98a65a971fa8bc9856720941c)
- Switches in the pinned version, compared with `scripts/launchers/strata.py` (MIT, all figures by Strata's authors and testers, all with larger cards) — [DETAILS.md (git)](https://github.com/Niko1221/strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/DETAILS.md):

| Switch | Effect | Measured | In `strata tune`? |
|---|---|---|---|
| `STRATA_ADAPT_OVERLAP=1` with `STRATA_ADAPT_LAG=1 STRATA_ADAPT_NOWAIT=0` | new experts are copied to the card while the next step runs; same tokens | RTX A4000, IQ3_XXS: 48.6 → 52.6 tok/s (+8.3 %), held to 12 GB 39.3 → 41.5 (+5.5 %); Tesla P100 +4.4 %. **Slower on two cards:** RTX 5070 under Windows -2.6 %, RTX 5090 Laptop -21 % | **no** |
| `STRATA_MTP_ROOM_MIN=TOKENS` | the draft layer's room holds experts while a long prompt is read | RTX 2060 SUPER 8 GB: reads 17 to 23 % faster; P100 held to 8 GB: +0.5 % | no; named in our notes |
| `STRATA_EXPDEC=1` | experts' inputs in shared memory, same bits | RTX 2080 Ti, IQ3_XXS: kernel takes 0.77 to 0.84 of the time, whole engine +1.1 % — [EXPERTDEC.md (git)](https://github.com/Niko1221/strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/EXPERTDEC.md) | yes, but the kernel is written for widths of 2560 and 640, Qwen4-35B has 2048 and 512 |
| `STRATA_IO_PF_STAGE=1` | experts read ahead from the SSD through a staging buffer | RTX 3060 with 32 GB of RAM +25.7 %, **with 16 GB -32.6 %** | no. Leave it off |
| `STRATA_L3_PF=1` | the CPU reads likely experts into its cache | RTX 3090: +5.8 % | yes. On the user's GTX 1660 it was slower (21.5 against about 31, see `05-output-speed.md`) |

- Search showed two issues about small Turing cards that were not opened: [#9403](https://github.com/Niko1221/Strata/issues/9403) (6 GB card: about 190 MiB less free memory at the start drops the prompt piece from 2,048 to 512 tokens and halves reading speed; title only) and [#9603](https://github.com/Niko1221/Strata/issues/9603) (RTX 2060 12 GB, known here).

### Inferences
- `STRATA_ADAPT_OVERLAP` is one line in the tuner and changes no answers. It needs all experts in RAM. Both PCs are planned with 16 GB, where about 14 GB of experts do not all stay in memory, so it probably does not apply there; only the server's real 31 GiB would allow it. Cards of the same age as ours (Volta, Pascal) gained, newer ones lost, so only a test decides.
- If #9403 holds for our version, the log line with the prompt piece's size is worth checking on every start with a screen on the card.

### Gaps
- Commits, releases and pull requests between 27 December, 21:33 and 29 December: not seen.
- No figure for any of these switches on an sm_75 card with 6 GB, except the ones in the project's own logs.

## llama.cpp: expert cache, `--fit`, direct I/O, kernels, drafts

### Takeaway
The pin is hours old and holds everything of December. The gain left is in **using** it: our launcher sets neither the RAM tier nor `--moe-cache-fit`. The new CUDA prompt kernel of 28 December is for RTX 50 only.

### Cited Findings
All MIT, all in our build.

| Change | What it does | For our cards | Does our launcher use it? |
|---|---|---|---|
| **RAM tier**, `--moe-cache-host-mib N` ([#33248](https://github.com/ggml-org/llama.cpp/pull/33248), merged 28 Dec) — [moe-cache.md (git)](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/docs/moe-cache.md) | pinned RAM between the card's cache and the model file, for models larger than the RAM. Long prompts fill it too. No figure in the commit | made for the 16 GB case | **no** (`third_party/bantam/run.sh`, `scripts/launchers/cluster.py`) |
| **`--moe-cache-fit`** (same page) | picks prompt piece, cache, RAM tier, load mode and threads from free memory; leaves 4 GiB of RAM free. It never picks the CPU's share | yes | **no**: `run.sh` plans by itself with `--fit off` |
| **Direct I/O** (same page) | when unpinned experts exceed 1.2 times the available RAM, 8 threads read them past the page cache. Closer to the limit the page cache stays faster. `LLAMA_MOE_CACHE_DIRECT_IO=1` or `0` forces it | by itself where it applies. Known gain (project's notes): RTX 5060 Ti held to 16 GB, 106.5 → 146.2 tok/s reading — [#33698](https://github.com/ggml-org/llama.cpp/pull/33698) | automatic; `tune` does not try the switch |
| **`scripts/moe-cache-tune.py`** (same page) | six server starts, then predicts the best split of misses between CPU and bus | yes | no; `run.sh` sets 0.8, taken from Bantam |
| Cache lookup inside the graph (same page) | no round trip to the CPU per layer; needs pinned experts and two free CPU threads | not with 16 GB: experts there are mapped, not pinned | known, `LLAMA_MOE_CACHE_IN_GRAPH` is in `tune` |
| Two-stage prompt kernel ([#34310](https://github.com/ggml-org/llama.cpp/pull/34310), 28 Dec) — [mmq-config.cuh (git)](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/ggml/src/ggml-cuda/mmq-config.cuh) | overlaps loading and computing of experts in prompts | **no**: only for RTX 50 and only Q4_K, Q5_K, IQ4_XS | in the build, never taken |
| Table of matrix-vector settings per card generation ([#36068](https://github.com/ggml-org/llama.cpp/pull/36068), 28 Dec) — [mmvq-config-turing.cuh (git)](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/ggml/src/ggml-cuda/mmvq-config-turing.cuh) | Turing has its own table. IQ2_XXS has an extra entry for small widths, IQ3_XXS and IQ3_S have none | a place to tune, no gain by itself | yes |
| The server saves a chat before another one with the same system prompt overwrites it ([#35898](https://github.com/ggml-org/llama.cpp/pull/35898), 28 Dec) (git) | fewer long prompts read twice with agents | yes | yes, by itself |
| CPU: rows without work are no longer converted ([#35105](https://github.com/ggml-org/llama.cpp/pull/35105), 29 Dec) (git) | less CPU work per miss; no figure | yes, small | yes, by itself |

- The repacking kernels for the CPU, which speed up other types, have no entry for IQ3 in this version — [repack.cpp (git)](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/ggml/src/ggml-cpu/repack.cpp)
- MTP and DFlash2 drafts for Qwen4 are set by our launcher already (`draft-mtp`, `draft-dflash2` in `scripts/launchers/cluster.py`).

### Inferences
- **Worth trying, no code needed:** on a PC with 16 GB of RAM start llama.cpp once with `--moe-cache-fit` in place of `run.sh`'s plan, and once with our plan plus `--moe-cache-host-mib`. The tier takes its RAM from the page cache, and the CPU's share reads through the page cache, so with a share of 0.8 the tier may bring nothing. Only a measurement decides.
- UD-IQ3_XXS has about 14 GB of experts (AGENTS.md). With 16 GB of RAM that is roughly 1.0 to 1.3 times what is free (own estimate), so close to the 1.2 limit, where the documentation itself says mapping can be faster. Trying `LLAMA_MOE_CACHE_DIRECT_IO=1` and `0` in `tune` costs two starts.
- llama.cpp stays the second engine here. None of this shows that it would pass RustingStrata on 6 GB.

### Gaps
- No published speed for the RAM tier was found: the commit text has none, and the pull request page was not opened.
- Open pull requests of llama.cpp after 28 December were not listed.

## Others that run Qwen4-35B-A3B on 6 to 8 GB

### Takeaway
No engine with new 6 GB figures was found. The difference in published numbers comes from three things: a smaller file, drafts, and leaving out weak experts. The third changes answers.

### Cited Findings
- **PolyStrata**, RTX 5060 Laptop 8 GB, 32 GB of RAM, UD-IQ2_XS, window of only 8K — [qwen4.md (page, copy of 5 Dec)](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/models/qwen4.md):
  - 54.8 tok/s without drafts, 72.1 to 72.4 with MTP (+32 %), 69.4 with DFlash2.
  - 68.9 to 82.6 with MTP plus `--vram-pool --kv q8_0 --defer-rank 4`; the same tuning line also names `--expert-profile --tail-skip 4`.
  - Reads 2,943 tokens at 1,152 to 1,300 tok/s. Peak 6.6 GiB on the card, 8.8 GiB of RAM.
  - No GTX 16, RTX 20 or 6 GB card on the page. Its licence is not on the page.
- **Strata, why a GGUF is faster than its own `.strata` pack on small cards** — [issue 8266 (page, copy of 6 Dec)](https://github.com/Niko1221/Strata/issues/8266): with packs the card computes every missing expert and fetches it over the bus, with a GGUF the CPU computes it. One user: about 10 against 101.5 tok/s (RTX 3070 Ti 16 GB, 24 GB of RAM, Balanced pack against UD-Q4_K_XL; the 10 is quoted from another issue). No answer from the maintainer.
- **GTX 1660 SUPER, stock clock, over 40 tok/s** ([gist](https://gist.github.com/Cavemanmining/ec39cc29b95909b529c5740d15d53b1e), search): known, in `02-gtx1660-rtx2060.md`.
- **RTX 2060, GSQ-RCO IQ3_XXS, 49.7 tok/s** ([llm-bench](https://llm-bench.io/benchmarks/cmxoahozp032l01oxdyrosdip), search title): the README has 47.6 from the same page. Not opened, so which figure is current is open.
- KTransformers, ik_llama.cpp and FreeToken: in the project's notes already (`expert_offload.md`, `gpu_speedups.md`); the searches brought nothing newer.

### Inferences
- "Compute the misses on the CPU and do not fetch them" is the trick that separates fast from slow on small cards. RustingStrata does this by default.
- PolyStrata's `--defer-rank` (not in our notes) is the only unknown switch among these. The page does not say what it does or whether answers change.

### Gaps
- "colibri-like engines": two searches, one of them naming colibri, returned no page about such an engine. This is not proof that none exists.
- Nothing newer than the project's notes was found for KTransformers, ik_llama.cpp or FreeToken on 6 GB; none of their pages was opened for this report.

## Smaller files at the same quality

### Takeaway
No new file of Qwen4-35B-A3B was found that is smaller at the same quality. GSQ-RCO IQ3_XXS (known here) stays the best candidate; Strata's Compact pack is small but clearly worse.

### Cited Findings

| File | Size | Distance from the original | For RustingStrata? | Source |
|---|---:|---|---|---|
| UD-IQ3_XXS (ours) | 17.2 GB | same next word 96.4 %, KL 0.034 | yes | [issue 8266 (page)](https://github.com/Niko1221/Strata/issues/8266) |
| GSQ-RCO IQ3_XXS | 15.54 GB | the makers report no loss (README) | yes | [QWEN4_35B.md (git)](https://github.com/Niko1221/strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/QWEN4_35B.md) |
| GSQ-RCO Q2_K_XL | 14.46 GB | not in these sources | types supported, by our notes | same |
| GSQ-RCO IQ2_S | 13.39 GB | loses on agent coding (our notes) | yes | same |
| Strata Compact | 11.49 GB | same next word 89.3 %, KL 0.213, a sure word changes in 3.7 % | **no**, own format | [model card (page, copy of 27 Dec)](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) |
| Strata Balanced | 22.64 GB | 96.8 %, KL 0.027 | no | same |

- The packs carry a guide of about 0.16 GiB that predicts the next experts, so that they can be read early; experts used often get more bits. Model Apache 2.0, engine MIT — [model card (page)](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)
- All files need the n-gram table besides: 11.52 GB in 4 bits or 21.76 GB in 8 bits — [model card (page)](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

### Inferences
- **GSQ-RCO Q2_K_XL (14.46 GB)** lies between the two GSQ files the project looks at and is 2.7 GB smaller than ours. That is room in 16 GB of RAM. Its quality has to be looked up first.
- The KL values for the UD files come from an issue author who read them in Strata's source; the packs' own values come from 36 prompts. Both only rank files, they do not measure tasks.

### Gaps
- Unsloth's and ISTA-DASLab's file lists were not opened, so a file uploaded after 28 December would be missed.

## What to do with it, in order

### Takeaway
Two settings to test and one development to watch. None has a figure for a 6 GB Turing card.

### Cited Findings
- Evidence for each row is in the sections above.

### Inferences

| Order | What | Card | Effort | Expected |
|---|---|---|---|---|
| 1 | llama.cpp: `--moe-cache-fit` and `--moe-cache-host-mib` as tries in `tune` | both, with 16 GB of RAM | two flags | unknown; made for this case |
| 2 | Strata: `STRATA_ADAPT_OVERLAP=1` with `STRATA_ADAPT_LAG=1 STRATA_ADAPT_NOWAIT=0` in `strata tune` | only a PC with more than 16 GB of RAM | one line | +4 to +8 % on two older cards, slower on two newer ones |
| 3 | RustingStrata: watch for the release after 1.9.1, then compare `STRATA_EXPERT_ADDRESSING=indirect` with patch 16 | both | porting most patches | shorter pause after a prompt, unmeasured |
| - | Not worth it: dense layer streaming, `STRATA_KQUANT_FMA`, `STRATA_IO_PF_STAGE` with 16 GB, the two-stage prompt kernel, Strata Compact | | | |

### Gaps
- All of this is reading. Nothing was built, run or measured.
