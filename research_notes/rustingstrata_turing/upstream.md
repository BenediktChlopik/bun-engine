# Upstream development of RustingStrata for speed on Turing (GTX 1660 / RTX 2060, 6 GB)

Date 2026-12-27. Labels: [M] measured by the named source, [C] claimed without numbers, [I] inferred by this researcher from source or numbers, [S] read in source code.
Method: clone of the public repo (main = v1.9.1, 5090dc56; the only branch-tip state read is main), plus issue/PR pages. Nothing was built or run. "Applies to 1.9.0" means `git apply --cached --check` against tag v1.9.0 succeeded; it does not mean it was compiled.

## Which releases exist after 1.9.0, and is 1.9.1 slower?

### Takeaway
Only v1.9.1 exists (27 Dec 2026, one day after 1.9.0). An independent A/B on a GTX 1660 SUPER 6 GB measured it 4.4% slower in decode than 1.9.0, because it places 41 fewer experts in VRAM; prefill is the same. This supports the user's observation for the GTX 1660. No 1.9.1 measurement on an RTX 2060 was found.

### Cited Findings
- v1.9.1 is tagged Latest; its notes list GPU memory tracking that accounts for pending buffers before placing experts, atomic KV resize, Vulkan scratch reservation, Gemma 4 opt-in resident decode, an IQ4_XS fix for Zen/Zen 2 and per-chat cached replies. No Turing kernel speedup is listed. — [Releases](https://github.com/RustingStudio/RustingStrata/releases)
- [M] Issue #656 (open, 27 Dec): GTX 1660 SUPER, i5-10400, 16 GB RAM, Windows 11, Qwen4-35B-A3B IQ4_XS, ctx 16384, kv f16, chunk 4096, `--mtp 1`, pp4096/tg128, ABBA, 10 reps per version: — [#656](https://github.com/RustingStudio/RustingStrata/issues/656)

| | 1.9.0 | 1.9.1 |
|---|---|---|
| decode tok/s (mean) | 53.6 | 51.2 (-4.4%) |
| prefill tok/s (mean) | 714.1 | 716.2 (+0.3%) |
| experts in VRAM | 483 (770 MB) | 442 (704 MB) |
| hit rate | 55.0% | 52.5-52.7% |

- [M] Same issue, margin sweep, one run of 3 reps each: — [#656](https://github.com/RustingStudio/RustingStrata/issues/656)

| version / margin | experts | hit rate | decode | peak VRAM MiB |
|---|---|---|---|---|
| 1.9.0 default | 483 | 55.2% | 52.5 | 5126 |
| 1.9.1 default | 442 | 52.8% | 50.1 | 5062 |
| 1.9.1 `--vram-margin 446` | 483 | 55.4% | 50.9 | 5190 |
| 1.9.1 `--vram-margin 384` | 524 | 57.8% | 52.7 | 5254 |
| 1.9.1 `--vram-margin 256` | 606 | 61.3% | 54.1 | 5382 |

- [C] The reporter links the drop to the memory accounting in 1.9.1. No maintainer reply was visible. — [#656](https://github.com/RustingStudio/RustingStrata/issues/656)
- The accounting comes from PR #653 (merged 27 Dec, +2205/-280 lines). Its author lists CUDA hardware validation as still pending. — [PR #653](https://github.com/RustingStudio/RustingStrata/pull/653)
- [S] 1.9.1 subtracts the not-yet-allocated recurrent-state copy (`pending_saved`) and lookup-table metadata from the expert budget; 1.9.0 subtracted only margin, lazy scratch, WDDM slack and `after_pools`. — [src/gpu_model.rs at v1.9.1](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/src/gpu_model.rs)
- [S] In 1.9.1 pool allocation must respect the full margin (`strict_margin`), where 1.9.0 could dip into it. — [commit 8b691096](https://github.com/RustingStudio/RustingStrata/commit/8b691096)
- 1.9.0 itself fixed CUDA kernel compilation on GTX 16 and RTX 20, which was broken in 1.8.9. — [Releases](https://github.com/RustingStudio/RustingStrata/releases), [PR #617](https://github.com/RustingStudio/RustingStrata/pull/617), [issue #636](https://github.com/RustingStudio/RustingStrata/issues/636)
- Issue #652 "[Bug]: qwen4 regression" was opened and closed around 26 Dec. Its text did not load. — [#652](https://github.com/RustingStudio/RustingStrata/issues/652)
- Issue #651 (open, 26 Dec, RTX 5060 Ti 16 GB, Windows, Qwen4 Q4_K_M, 256K, kv q8, mtp 1) [M]: `--chunk 1024` raised the hit rate from 87.5% to 91.9% but lowered warm decode from 40.2 to 32.3 tok/s; `--arena --prefill-cpu` lowered cold decode from 37.9 to 32.8. The reporter suspects WDDM shared memory; the maintainer says that is unproven. — [#651](https://github.com/RustingStudio/RustingStrata/issues/651)

### Inferences
- [I] The 41 lost experts are about 66 MB, and `--vram-margin 446` (512 - 66) restores exactly 483. That matches the `pending_saved` + metadata subtraction. The same subtraction is outside any Windows-only branch, so Linux should lose experts too.
- [I] 1.9.1 reserves memory that 1.9.0 allocates later anyway, so 1.9.0 ends with less VRAM free than its nominal margin. 1.9.0 is faster partly because it uses the safety reserve.
- [I] At equal residency (483) 1.9.1 was still at 50.9 against 52.5, but these are single runs with a spread larger than the gap. Not proof of a second regression.
- [I] Staying on 1.9.0 and backporting single commits is reasonable; there is no Turing speed reason to move to 1.9.1 whole.
- [I] Lowering `--vram-margin` should also help 1.9.0, but that was not measured. Upstream documents 256 as usable on a GPU without a display and says 128 runs out of memory ([USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/USAGE.md)).

### Gaps
- No 1.9.1 vs 1.9.0 test on an RTX 2060, on Linux, at 256K, or with UD-IQ3_XXS.
- Content of #652.

## What do #6, #134, #139, #152, #189, #251 say?

### Takeaway
All six predate 1.9.0 and their code results are already in it. The GTX 1660 has a dedicated fast int8 prefill path. The RTX 2060 has none: it still runs prefill in f16 on tensor cores, with no int8 GEMM.

### Cited Findings
- **#6** (PR, merged 8 Nov): first sm_75 path, developed on an RTX 2060 6 GB + Ryzen 5 7600X, 31 GB RAM. f16 m16n8k16 becomes two m16n8k8 steps, cp.async becomes register copies, int8 GEMM is off. [M] Qwen3.6-35B UD-Q2_K_XL, ctx 8192, ~2.6 GB experts resident, one run: prefill 236/1201/1443 tok/s at 512/2048/4096, decode 66/63/61. At 128K with kv q8: prefill 467, decode about 32. — [PR #6](https://github.com/RustingStudio/RustingStrata/pull/6)
- **#134** (PR, merged 29 Nov): GTX 16 cards use CUDA-core FMA (`MMA_FMA`) instead of slow emulated m16n8k8. [M] GTX 1660 SUPER locked at 1200 MHz, Qwen3.6 UD-Q2_K_XL: prefill 103 to 214 tok/s at 4K, 88 to 162 at 16K; decode unchanged. RTX 20 keeps tensor cores. — [PR #134](https://github.com/RustingStudio/RustingStrata/pull/134)
- **#152** (PR, merged 1 Dec): native `__dp4a` int8 prefill GEMM and f16x2 prefill attention for TU11x. [M] GTX 1650 Max-Q: 191.5 to 420.1 tok/s at 4K, 115.4 to 254.9 at 32K. [M] GTX 1660 SUPER (1200 MHz), 4K/16K/32K: 214/161/121 before; 399/321/254 with the PR; 561/419/313 with IQ2_XS also on int8. Decode did not change materially. — [PR #152](https://github.com/RustingStudio/RustingStrata/pull/152)
- In #152's per-type kernel test on the 1660 SUPER, IQ3_XXS went from 1.33 to 4.49 TFLOP/s [M]. — [PR #152](https://github.com/RustingStudio/RustingStrata/pull/152)
- **#139** (issue, closed 4 Dec): decode restarted at 5-8 tok/s after each long prompt and took tens of seconds to climb to 25-29 (Qwen3.8 Flash-Next, 1.4.2) [M]. Since 1.4.6 a prompt in `serve` moves at most 10% of expert slots. `STRATA_PREFILL_PROTECT=0` lets prompts place freely; `=strict` moves nothing. No after-fix numbers were posted. — [#139](https://github.com/RustingStudio/RustingStrata/issues/139), [commit 30ab63be](https://github.com/RustingStudio/RustingStrata/commit/30ab63be)
- **#189** (issue, closed 4 Dec): the Qwen4 support request, resolved in 1.5.0. Not a Turing issue; its fix lets `--ple` find an n-gram shard in another folder. — [#189](https://github.com/RustingStudio/RustingStrata/issues/189)
- **#251** (issue, open): RTX 2080 Ti **22 GB** (sm_75 with tensor cores), 1.6.0, Qwen4 GSQ-RCO IQ3_XXS [M]: `bench` decode 99.2 / 147.5 / 158.9 / 147.0 / 159.9 at mtp 0/1/2/3/4 with all experts resident; `serve` 112.7-116.2. An enabled `--mmproj` halved serve decode to 55.6; `STRATA_VISION_CPU=1` restored 109.5-115.2. kv q4 was slower than q8 in serve (42.5 vs 55.3-55.6). The maintainer could not reproduce the projector cost on a 3060 with newer code. — [#251](https://github.com/RustingStudio/RustingStrata/issues/251)
- [S] Checked in the local 1.9.0 copy: `no_tensor_cores` selects the FMA + dp4a path for "GTX 16" names, IQ2_XS/IQ2_S are on int8 there, and `STRATA_PREFILL_PROTECT`, `STRATA_KV_HOST`, `STRATA_CUDA_QSA_GATHER`, `STRATA_NVRTC_OPTS` all exist. — [src/cuda/mod.rs at v1.9.0](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/src/cuda/mod.rs)

### Inferences
- [I, S] On an RTX 2060, `STRATA_GEMM_FMA=1` sets `mma_fma`, and `dp4a_gemm` follows from it, so 1.9.0 can already be switched to int8 dp4a prefill there. Nobody published a 2060 result. Prefill attention would also leave the tensor cores, so it may win or lose. A cheap A/B, no code change.
- [I] #251 does not transfer to 6 GB: that card held all or most experts in VRAM.
- [I] #251's warning about kv q4 has to be weighed against the VRAM it frees on 6 GB, which was not its test case.

### Gaps
- No upstream RTX 2060 numbers for Qwen4 or for any release since PR #6.

## Which other issues, PRs and settings matter?

### Takeaway
For 256K on 6 GB the strongest measured upstream lever is moving the KV cache to host RAM, followed by `--mtp 1`. Both are already in 1.9.0.

### Cited Findings
- KV in host RAM [M]: GTX 1660 SUPER (1300 MHz lock), Ryzen 7 5700X, 32 GB DDR4-3000, Qwen4 UD-IQ2_XXS, `--ctx 262144 --kv q4`: — [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/USAGE.md)

| setting | experts in VRAM | decode | decode at 28K | prefill (28K) |
|---|---|---|---|---|
| KV in VRAM | 333 | 37.6 | 34.3 | 315 |
| `STRATA_KV_HOST=all` | 1825 | 42.7 | 38.1 | 321 |
| `STRATA_KV_HOST=all --chunk 2048` | 2453 | 44.3 | 40.0 | 311 |

- The same docs say chunk 2048 cuts Qwen4's prefill buffers from 1141 to 611 MB. Qwen3.6 loses with host KV (-8% short, -55% at 28K); Qwen4's sparse attention gains. — [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/USAGE.md)
- KV at 262144 tokens with q8 takes 2720 MB for Qwen4 [M, log]. — [#542](https://github.com/RustingStudio/RustingStrata/issues/542)
- MTP [M], GTX 1660 SUPER stock clocks, 1.8.8, ctx 32768, kv q8: — [PR #592](https://github.com/RustingStudio/RustingStrata/pull/592)

| Qwen4 file | experts in VRAM | mtp 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| UD-IQ2_XXS | 1880 | 51.2 | 59.6 | 59.4 | 59.5 |
| UD-Q2_K_XL | 1066 | 42.1 | 48.4 | 45.0 | 40.9 |

- PR #592 (open) would make `serve`/`chat` on CUDA draft by default, capped at 1 with experts outside VRAM. [M] It gave +20% on both Qwen4 files against no drafts. It adds nothing over passing `--mtp 1` explicitly. — [PR #592](https://github.com/RustingStudio/RustingStrata/pull/592)
- `--ple-rows disk` [M]: 1660 SUPER, Qwen4 UD-IQ2_XXS, 32 GB RAM, 64K ctx, chunk 2048, mtp 1: prefill 400 vs 424 tok/s, decode 59 vs 60.5, while the 11.5 GB n-gram table needs no RAM. — [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/USAGE.md)
- `--tail-skip 6` [M]: +6% decode on the 1660 SUPER with Qwen3.6, but it changes answers. — [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/USAGE.md)
- CPU expert decoding, #542 [M]: Ryzen 4600H + GTX 1650, Qwen4 IQ4_XS, 256K, host KV: slow PDEP cut decode from 28.6 to 19.7 tok/s on Zen 2 (prefill unchanged at 322). Fixed in 1.9.1. — [#542](https://github.com/RustingStudio/RustingStrata/issues/542)
- PR #603 (open): CPU worker sleeps with backoff instead of spinning 2 ms across the pool. No numbers in the PR; the maintainer asked for measurements and noted the sleep also hits CUDA. — [PR #603](https://github.com/RustingStudio/RustingStrata/pull/603)
- PRs #628, #629, #633 (open): opt-in CPU SIMD work for Q4_K/Q6_K, RMSNorm/softmax and attention, seen by title only. — [open PRs](https://github.com/RustingStudio/RustingStrata/pulls?q=is%3Apr+is%3Aopen)
- `STRATA_CUDA_QSA_GATHER=auto` reads only the selected cells in long prefill. Upstream calls it experimental, off by default. — [USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.1/docs/USAGE.md)
- NVRTC flags [S]: the engine passes only `--gpu-architecture` and `-std=c++17`, plus whatever `STRATA_NVRTC_OPTS` holds. — [src/cuda/nvrtc.rs](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/src/cuda/nvrtc.rs)
- Other sm_75 items by title: #17 (sm_75 rejected on NVRTC 13.x, closed), #407 (sm_75 launch bounds, merged), #452 (Vulkan NVK on 1660 Ti Mobile, open). — [issue search](https://github.com/RustingStudio/RustingStrata/issues?q=is%3Aissue%202060%20OR%201660%20OR%20turing), [PR search](https://github.com/RustingStudio/RustingStrata/pulls?q=is%3Apr+1660+OR+2060+OR+turing+OR+sm_75+OR+%22GTX+16%22)

### Inferences
- [I] Starting point to test on 1.9.0 for the target: `--ctx 262144 --kv q4 --mtp 1 --chunk 2048` with `STRATA_KV_HOST=all`; on 16 GB RAM add `--ple-rows disk`. The combination was not measured upstream, and the individual gains must not be added up.
- [I] Host KV and experts compete for RAM, so the gain measured with 32 GB may not hold with 16 GB.
- [I] The QSA gather could matter at 256K, but no Turing CUDA number was found.

### Gaps
- No upstream measurement for UD-IQ3_XXS on either card.
- No measurements of alternative NVRTC flags or of `STRATA_PREFILL_PROTECT` modes on Turing.
- No open PR for an int8 tensor-core GEMM on RTX 20 appeared in the searches; the search was not exhaustive.

## Which commits after 1.9.0 could be backported singly?

### Takeaway
Two are worth it for speed: the multi-threaded upload (PR #650), and the Zen/Zen 2 fix (only for those CPUs with IQ4_XS tensors). Avoid the memory-budget group, which carries the measured regression.

### Cited Findings

| Commit | What | Effect | Applies to 1.9.0 |
|---|---|---|---|
| [85ba5282](https://github.com/RustingStudio/RustingStrata/commit/85ba5282) (PR #650) | up to 4 threads fill the CUDA upload ring for copies of 256 KiB or more; 3 files, +148/-1 | see below | yes |
| [1d41e8a8](https://github.com/RustingStudio/RustingStrata/commit/1d41e8a8) (#542) | no PDEP for IQ4_XS on Zen/Zen 2; 1 file | removes a 19.7 vs 28.6 tok/s loss there, nothing on other CPUs | yes |
| [647d9329](https://github.com/RustingStudio/RustingStrata/commit/647d9329) (#651) | correct chunk reporting | no speed effect | yes |
| [0251bab8](https://github.com/RustingStudio/RustingStrata/commit/0251bab8) (#642) | penalties apply in greedy GPU decode | correctness, no speed claim | yes |
| [0f945f1e](https://github.com/RustingStudio/RustingStrata/commit/0f945f1e) (#565) | chats sharing a system prompt keep their cached replies | may avoid repeated prefill | no, conflicts |
| [8b691096](https://github.com/RustingStudio/RustingStrata/commit/8b691096) (#492) | full margin enforced at placement | safer, can mean fewer experts | yes, not advised for speed |
| 0e96a6b4, 88a5adde (PR [#653](https://github.com/RustingStudio/RustingStrata/pull/653)) | budget ledger, atomic KV growth | belongs to the group behind the #656 drop | no, needs the whole arena series |

- PR #650 [M], RTX 3060, Xeon E5-2697 v2, DDR3, PCIe 3.0: copy rate for 704 KiB 4.9 to 9.9 GB/s, for 256 KiB 4.2 to 6.6. Qwen3.8 Flash-Next IQ3_XXS with 3,456 of 24,576 experts in VRAM: first token 10.3 to 8.9 s, decode step unchanged (103-104 ms). Qwen4 with all experts in VRAM: no gain. The author notes nothing is gained where one thread already fills the bus or weights are registered with the device. — [PR #650](https://github.com/RustingStudio/RustingStrata/pull/650)

### Inferences
- [I] For 6 GB cards #650 should help mainly prefill and expert loading, not decode. A Qwen4 IQ4_XS expert is about 1.6 MB (704 MB / 442 in #656) in three matrices, so single matrices likely exceed 256 KiB; IQ3_XXS is smaller but probably still above it.
- [I] The upload crew is the lowest-risk backport: small, self-contained, same bytes and order according to its author.

### Gaps
- #650 was not tested on Turing. No backport was compiled or run here.
