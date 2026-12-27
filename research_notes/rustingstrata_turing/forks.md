# Forks of RustingStrata (and Strata) with speed ideas for GTX 1660 / RTX 2060 (sm_75, 6 GB)

Method, 2026-12-27: GitHub's fork list (191 forks) was read; the public forks were fetched with git into /tmp and compared with upstream tags and PR heads. "In 1.9.0" = checked by grep/ancestry in tag v1.9.0. "Port" = dry run with `git merge-tree` of that single commit onto v1.9.0; nothing was built or run. "Measured" = measured by the fork's author, not reproduced. The commit pages linked below were read through git.
Caution: the local copy /home/claude/bun-engine/third_party/rustingstrata is version 1.9.0 but NOT unmodified: it has extra files `src/draftbridge.rs`, `src/specfit.rs` and changed `gpu_model.rs`, `lib.rs`, `ngram.rs`. A patch made for the tag may need adjusting there.
Upstream is already at v1.9.1 (2026-12-27).
Licence: motchii709, helton-godoy, st0rer, eiselems, x-Pepsy, okada-shogo and marcomartini97 all carry RustingStrata License 1.0 (use, modification and distribution allowed; no resale of the engine itself; keep notice, name the original author, describe changes, same licence) — [LICENSE.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/LICENSE.md). Strata is MIT — [Strata LICENSE](https://github.com/Niko1221/strata/blob/main/LICENSE).

## What does motchii709/RustingStrata change, commit by commit?

### Takeaway
There is one single commit (13 files, +3375/-301), so there is no per-change measurement. Its headline 44.4 tok/s is approximate (experts dropped); lossless is 29.7 in `bench` and only 11.92 in real generation. Useful as a source of small ideas, not as a base.

### Cited Findings
- Commit `b5785287`, 2026-12-09, base `2df232d` (2026-12-04), older than v1.9.0; whole-branch merge onto v1.9.0 conflicts in 10 source files — [commit](https://github.com/motchii709/RustingStrata/commit/b5785287d8b253a9f748204873cf8b288d28def2)
- MEASURED: GTX 1650 4 GB, Ryzen 5 5500, 24 GB DDR4-2133, Windows 11, Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, ctx 4096, KV turbo2, pp256/tg128, 1 rep. Settings and features change together between rows, all on the fork — [report PR #70](https://github.com/jimoto-no-llm/bench-of-us/pull/70):

| Setting | Prefill | Decode | Exact? |
|---|---|---|---|
| mtp 0, chunk 2048, margin 512 | 16.0 | 20.0 | yes |
| mtp 1, chunk 512, margin 384 | 22.4 | 21.4 | yes |
| mtp 1 + n-gram 16, chunk 256, margin 320 | 72.1 | 29.7 | yes ("lossless") |
| same + tail-skip 4 | - | 44.4 | no |
| real text 128 tok, mtp 1 + n-gram 16, tail-skip 0 | - | 11.92 | yes |
| real text 128 tok, mtp 0 + n-gram 16, chunk 128, tail-skip 2 | - | 33.66 | no |
| real text 384 tok, same | - | 31.42 | no |

- Same report: tail-skip 1 collapsed into repetition; 5 threads were best on 6 cores, and 6 threads with --fast-cpu fell to 12.6 tok/s; `--pin` with `STRATA_NO_TRIM_WS=1` gave 20.71 against 31.42 — [report PR #70](https://github.com/jimoto-no-llm/bench-of-us/pull/70)

Contents of the commit (all from [the commit](https://github.com/motchii709/RustingStrata/commit/b5785287d8b253a9f748204873cf8b288d28def2); status checked in [v1.9.0](https://github.com/RustingStudio/RustingStrata/tree/v1.9.0)):

| Change | Exact? | In 1.9.0? |
|---|---|---|
| Decode attention reads/dequantizes V only after softmax and skips it when all heads weigh < 1e-6 (label "lossless" is the author's; it drops tiny terms) | nearly | No |
| turbo2 KV really packed at 2.25 bit/value (upstream stores turbo2 in 4-bit slots) | as turbo2, lossy | No |
| Q4/Q2/turbo KV unpack with wider loads and f16x2 arithmetic, branch-free tq_nearest | intended same | Partly (1.9.0 has an f16x2 path, still loop tq_nearest) |
| QSA mask tested before K/V tiles are loaded in prefill | yes | Yes, own version |
| Prefill staging 16 -> 8 experts per group, 3 -> 2 groups (less VRAM) | yes | No (16 / 3 constants) |
| CPU/GPU share in prefill adjusted proportionally instead of 2% steps | placement only | No, not checked line by line |
| AVX2 dot2/dot3 and 4-row/2x2 CPU kernels for IQ3_XXS, IQ3_S, IQ4_XS | intended bit-exact | No generic int_dot2; 1.9.0 has 4-token dots and packed 2-row IQ4_XS |
| RAM cache for n-gram (PLE) rows, `STRATA_PLE_CACHE_MB` | yes | No RAM row cache; 1.9.0 has `--ple-rows ram/disk/auto` |
| `STRATA_ROUTE_BIAS` / `STRATA_LOCALITY_BIAS`: prefer experts already in VRAM | NO | No |
| `STRATA_CED_THETA` skipping, tail-skip | NO | tail-skip yes, CED no |
| Blocking CUDA wait on by default | yes | Yes as `STRATA_CUDA_WAIT=blocking`, default spin |
| Windows: DXGI VRAM budget, RAM pinning, thread affinity, random-access file flag | yes | Partly/no |
| Periodic profile saving, LoRA merge cache, `STRATA_THINK_TEMP` | n/a | Not relevant to speed of plain decode |

### Inferences
- With a 256K window the sparse-V skip and the smaller staging are the only motchii ideas that look worth a separate patch. Qwen4 attends to QSA-selected blocks, so the V-skip gain could be small. No number exists.
- True 2.25-bit turbo2 would free KV room at 256K, but the quality cost at that length is untested.

### Gaps
- No A/B of any single motchii change; no result above 4K context; no comparison with its own base commit.

## What do PedroRossi's fork and other forks change for Turing or low-VRAM cards?

### Takeaway
The most important Turing work (GTX 16 FMA path, `__dp4a` prefill, IQ2_XXS shared tables, MTP shortlist, KV growth, sm_75 compile fix) is already in 1.9.0. What is left and best supported: helton-godoy's CPU-worker/page-cache fixes (measured on sm_75, exact) and eiselems' prefill-slab lending (measured on an 8 GB card, exact). Both need hand porting.

### Cited Findings

**Already in 1.9.0 (do not port)**
- GTX 16 FMA path, first in v1.4.4 (merge #134): GTX 1660 SUPER prefill 103 -> 214 tok/s at pp 4096 — [8ec65f76](https://github.com/RustingStudio/RustingStrata/commit/8ec65f76)
- `__dp4a` int8 prefill for TU11x (v1.4.6) and its extension to IQ2_XS/IQ2_S (v1.5.0) — [e03a9c4b](https://github.com/RustingStudio/RustingStrata/commit/e03a9c4b), [a6f6590d](https://github.com/RustingStudio/RustingStrata/commit/a6f6590d)
- PedroRossi's tail-skip (v1.5.1), IQ2_XXS tables (v1.8.2), MTP pause fix (v1.8.3) and `--ple-rows` (v1.8.9) are in — [cd4e9baf](https://github.com/RustingStudio/RustingStrata/commit/cd4e9baf), [b5d4d2e9](https://github.com/RustingStudio/RustingStrata/commit/b5d4d2e9), [36fc610d](https://github.com/RustingStudio/RustingStrata/commit/36fc610d)
- sm_75 compile fix #617 is in 1.9.0; PedroRossi reports 1.8.9 does not compile its CUDA kernels for the 1660 without it — [PR #592](https://github.com/RustingStudio/RustingStrata/pull/592)
- x-Pepsy's `qwen4-35b-6gb` prefill/CPU commits (MTP head only fills KV, PLE on the thread pool, work on threads that come) are upstream as `cfb92a63`, `1e2a52cc`, `30c4ca52` — [upstream commit](https://github.com/RustingStudio/RustingStrata/commit/cfb92a63)
- KV growth exists as opt-in `STRATA_KV_GROW_MOE=1`. x-Pepsy's early version, 6 GB card, ctx 131072: full KV 67.9 tok/s and 60.8% hits; 8192 allocated 108.0 tok/s and 81.1% hits; prefill 770 -> 1016. This is old code and the model is not named in the commit — [badc1759](https://github.com/x-Pepsy/RustingStrata/commit/badc1759)

**PedroRossi, not in 1.9.0**
- `feat/mtp-head-default`, open PR #592: MTP on by default. MEASURED GTX 1660 SUPER 6 GB, Ryzen 7 5700X, ctx 32768, KV q8, 26-247 token prompts, 400 output: UD-IQ2_XXS 51.2 -> 61.3; UD-Q2_K_XL 42.1 -> 50.5; Qwen3.6 UD-Q2_K_XL 61.4 -> 71.3. The same effect is available in 1.9.0 with `--mtp 1`; no patch needed. 2 drafts were slower on one file. Drafts do not alter the text by themselves, but the changed expert placement can. Merges cleanly — [PR #592](https://github.com/RustingStudio/RustingStrata/pull/592)
- `fix/graph-int8-rows`: a recorded graph could write to a freed int8 buffer. Correctness fix, no speed claim, applies cleanly to 1.9.0 and 1.9.1, in neither — [575594f5](https://github.com/PedroRossi/RustingStrata/commit/575594f5)

**helton-godoy, `feat/qwen4-max-perf-gtx1650` (base 1.8.6; GTX 1650 Mobile 4 GB, i5-11300H with AVX-512, 32 GB)**. Final campaign: Swift-Qwen4-35B-A3B IQ4_XS, ctx 16384, KV q5, n=6 alternating pairs — [experiment log](https://github.com/helton-godoy/RustingStrata/blob/feat/qwen4-max-perf-gtx1650/bench/gtx1650/data/opt-qwen4-max/PLAN.md)
- Prefetch thread started outside the pinned worker pool, plus no page eviction (`STRATA_COLD_KEEP=1`, `STRATA_NO_PAGEOUT=1`, new `STRATA_CPU_PREFETCH=0`): decode code 24.15 -> 29.10 (+20.5%), prose 23.57 -> 27.55 (+16.9%), pp2048 33.22 -> 36.20. Numerically exact. In 1.9.0 the prefetch thread is still started inside `pool.install` (cpu_worker.rs:154-160), only when the model does not fit in RAM; the two page variables already exist — [3f899655](https://github.com/helton-godoy/RustingStrata/commit/3f899655), [v1.9.0 cpu_worker.rs](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/src/cpu_worker.rs)
- 8-row AVX-512 IQ4_XS/Q4_K tiles: prefill +10 to +13%, needs an AVX-512 CPU, not IQ3_XXS — same log
- CUDA kernels for sm_75 (two-row Q4_0/IQ4_NL reads, DeltaNet snapshots every 4th token): prose decode +3.9%, code +2.7%, 2048-token prefill +4%. In 1.9.0 the snapshot stride is Vulkan only — same log
- `--chunk 1024` instead of 512: 1K prefill +20%, decode unchanged. Setting only — same log
- Rejected there: chunk 256 (-21% prefill), huge pages, margin 256 (OOM), T-MAC tables, `iq4_nl` requant — [changelog](https://github.com/helton-godoy/RustingStrata/blob/feat/qwen4-max-perf-gtx1650/docs/gtx1650/CHANGELOG.md)
- `--dense-requant q4_0+head`: dense weights re-encoded at load, 649.5 MiB freed on real weights (520 -> 870 experts in VRAM). LOSSY: perplexity +1.88% in one test, +5.05% on code+prose. Its large gains (decode 28.05 -> 40.35) come from a synthetic random-weight model — [benchmarks](https://github.com/helton-godoy/RustingStrata/blob/feat/qwen4-max-perf-gtx1650/docs/gtx1650/benchmarks.md)
- `--kv-block-cache-mib 64`: VRAM cache for KV blocks when the KV is in RAM. Decode 27.30 -> 34.20 (+25.3%) at pp4096, KV f16, synthetic model; bit-identical output on a mini model. Not in 1.9.0 — [4cfd12d8](https://github.com/helton-godoy/RustingStrata/commit/4cfd12d8), [benchmarks](https://github.com/helton-godoy/RustingStrata/blob/feat/qwen4-max-perf-gtx1650/docs/gtx1650/benchmarks.md)
- `--ple-cache-mib 256`: synthetic prefill +4.5/+9.3%, decode about +2%; neutral between 128 and 512 MiB on the real model — same files
- Expert profile keyed by model file, so two quants do not share a wrong profile: exact, applies cleanly, no gain measured — [a1090562](https://github.com/helton-godoy/RustingStrata/commit/a1090562)

**x-Pepsy, RTX 2060 6 GB (the closest match to one target card)**
- Settings sweep, Qwen4-35B-A3B UD-IQ4_XS, 31 GB RAM, ctx 131072, pp 4096, prefill/decode: KV q4 chunk 1024 with 8 threads 542.1/50.5; chunk 1536 604.8/50.5; chunk 4096 with 8 threads 854.6/44.8; chunk 4096 with default threads 857.8/39.9; q2 860.2/39.5; q8 chunk 4096 844.5/28.1 (60 experts left) — [8fa4b9b2](https://github.com/x-Pepsy/RustingStrata/commit/8fa4b9b2)
- Versioned routing profile (decode and prompt routing kept apart): same hit rate, about 30% fewer swaps, decode within noise on the 2060. Not in 1.9.0, conflicts in expert_cache.rs/weights.rs — [8fa4b9b2](https://github.com/x-Pepsy/RustingStrata/commit/8fa4b9b2)
- Follow-up: fresh profile 17 tok/s against 45 with a learned one (RTX 3060 Laptop) — [6bb34691](https://github.com/x-Pepsy/RustingStrata/commit/6bb34691)

**eiselems, `perf-170` (base 1.7.0; RTX 3070 8 GB sm_86, Ryzen 5600X, Qwen4-35B-A3B UD-IQ4_XS, 128K)**
- Prefill buffer lent to the expert cache between prompts: decode at 1k/32k/64k/120k 70.7/73.5/71.9/71.5 -> 76.3/80.0/79.3/75.9 (+6 to +10%), 643 more slots, hits 66-68% -> 75-80%, prefill unchanged. Not in 1.9.0; its nearest feature is `--chunk dynamic`, which grows a small resting buffer. Conflicts in 2 files — [e7a31c79](https://github.com/eiselems/RustingStrata/commit/e7a31c79)
- Kernel fusion and deferred expert swaps: decode 80.0 -> 84.4 (+5.4%). 8 conflicting files; the swap part is the separable one, since 1.9.0 `swap()` still places experts in line — [9c9cfa1c](https://github.com/eiselems/RustingStrata/commit/9c9cfa1c)
- Short prompts use only the buffer rows they need and compute part of the misses on the CPU: 110-token follow-up 601 -> 489 -> 355 ms. The first part has bit-identical prompt logits — [73f864c3](https://github.com/eiselems/RustingStrata/commit/73f864c3), [924cdf6a](https://github.com/eiselems/RustingStrata/commit/924cdf6a)
- MTP head uses its own QSA index: 120K decode 91.0 -> 94.9, 64K 93.9 -> 97.0. One conflicting file — [143915e5](https://github.com/eiselems/RustingStrata/commit/143915e5)
- `STRATA_ROUTE_BIAS`, `STRATA_TAIL_RENORM`: approximate, off by default — [e5744fa8](https://github.com/eiselems/RustingStrata/commit/e5744fa8)

**st0rer (base 1.8.8 synced; CMP 50HX 20 GB, TU102 sm_75 with tensor cores, Haswell AVX2, DDR3)**. Mostly measured with Qwen3.8-Flash-Next and 20 GB, so numbers do not transfer to 6 GB.
- int8 tensor-core prefill (m8n8k16) for sm_75, excludes TU116/117, i.e. RTX 2060 only. 1.9.0 enables int8 MMA only for sm_80+. No A/B number found — [6cc03181](https://github.com/st0rer/RustingStrata/commit/6cc03181)
- CONFLICTING evidence: phorel on an RTX 2060 SUPER 8 GB found Q4_K and IQ1_M the same or slower with that path; only Gyro types gained (241 -> 288) — [14fedd19](https://github.com/phorel/RustingStrata/commit/14fedd19)
- `STRATA_KV_GROW_MOE=1` crash (Xid 13) on sm_75, fixed by `__launch_bounds__(256, 3)` on `deltanet_seq` plus pointer handling. With it, 128K gained 921 experts and decode went 83.9 -> 93.9. 1.9.0 still has (256, 4) with the same 2048-float buffer, so the risk may exist there; not reproduced. Conflicts — [a2edc0f1](https://github.com/st0rer/RustingStrata/commit/a2edc0f1)
- Asynchronous swaps and warm profile: warmed profile raised hits 58 -> 95% and decode 60 -> 84 tok/s. The gain is the profile, not code — [109fdd5f](https://github.com/st0rer/RustingStrata/commit/109fdd5f)
- CPU: two-token AVX2 kernels, IQ3_XXS only +2.4%; timer check every 256 spins (author: about 8.5% of CPU cycles); IQ3 repack needs about 22 GB more RAM — [fb52ea1c](https://github.com/st0rer/RustingStrata/commit/fb52ea1c), [tuning guide](https://github.com/st0rer/RustingStrata/blob/main/docs/XEON_CMP50_QWEN_TUNING.md)
- Verify batches up to 8 rows on CUDA: helps repeated text; fresh prose stayed about 87 — [0e664966](https://github.com/st0rer/RustingStrata/commit/0e664966)

**Others**
- okada-shogo, prefill ring with 4 staging sections: RTX 3070, Qwen4-35B IQ3_XXS, 2300 tokens 2128 -> 2217 (+4%), decode unchanged; RTX 2070 SUPER on PCIe 2.0 x4 LOST 3%. Conflicts in 1 file — [ee871282](https://github.com/okada-shogo/RustingStrata/commit/ee871282)
- okada-shogo, AVX2 8-token kernels: prefill 364.3 -> 374.6 with --prefill-cpu, other model; bit-exact — [26184062](https://github.com/okada-shogo/RustingStrata/commit/26184062)
- marcomartini97 (RTX 2080 SUPER 8 GB, sm_75; 64 GB desktop in the commit): RAM tier for the n-gram table, Qwen4-35B at 200K, 32K prefill 29% and 131K prefill 23% faster with the table cold. Keeps a 14 GiB RAM reserve, so little use at 16-32 GB. Branch conflicts in 30+ files — [67e988cb](https://github.com/marcomartini97/RustingStrata/commit/67e988cb)
- keylimesoda (GTX 1650 Max-Q): its CPU kernels came upstream in v1.8.3 — [2c5ad7e2](https://github.com/RustingStudio/RustingStrata/commit/2c5ad7e2)
- phorel: RTX 2060 SUPER, Q5_K CPU kernel 29 -> 57 and n-gram drafts 50 -> 73 on file rewrites; equivalents (dot4_q5k, --spec-type) are in 1.9.0 — [f564090e](https://github.com/phorel/RustingStrata/commit/f564090e), [9a56c15c](https://github.com/phorel/RustingStrata/commit/9a56c15c)
- ZeroX8, paged KV: CUDA launchers exist but had not been run on an NVIDIA card — [KV_STREAM.md](https://github.com/ZeroX8/RustingStrata/blob/main/docs/KV_STREAM.md)
- nzxl101: RTX 3060 12 GB, 256K, q8 KV, 72-73 tok/s warm; no sm_75 data — [2eec5b71](https://github.com/nzxl101/RustingStrata/commit/2eec5b71)
- chaudhryfaisal (2x T4): only a plan and an early sm_75 patch; superseded — [5007ad65](https://github.com/chaudhryfaisal/RustingStrata/commit/5007ad65)
- Upstream v1.9.1 adds multi-threaded copies for CUDA uploads (up to 4 threads, no number in the commit) and avoids slow IQ4_XS unpacking on older Zen CPUs — [85ba5282](https://github.com/RustingStudio/RustingStrata/commit/85ba5282), [d3e31754](https://github.com/RustingStudio/RustingStrata/commit/d3e31754)

### Inferences
Order of patch candidates for 1.9.0 (my judgement):
1. No patch: `--mtp 1`, KV q4, threads = physical cores (test one fewer), chunk 1024-1536 for decode or 4096 for prefill, a learned profile, and on low RAM `STRATA_COLD_KEEP=1 STRATA_NO_PAGEOUT=1`.
2. Prefetch thread outside the worker pool: small, exact; matters when the model does not fit in RAM, mainly with `--pin`.
3. Prefill-slab lending (e7a31c79): exact in intent, both cards; on 6 GB the relative gain could be larger, but this is untested.
4. Deferred swaps (part of 9c9cfa1c) and MTP QSA (143915e5): both cards, the latter for long context.
5. deltanet launch bounds before relying on KV growth at 256K.
6. KV block cache, only if the KV is kept in RAM.
7. int8 tensor cores: RTX 2060 only, benchmark first because evidence conflicts.
- IQ4_XS kernel gains do not carry over to UD-IQ3_XXS experts.

### Gaps
- No fork gives before/after numbers for Qwen4-35B-A3B UD-IQ3_XXS at 256K on a 1660 or 2060.
- Clean `merge-tree` is textual only; nothing was compiled.
- The gains were measured on different bases and must not be added up.
- Many small/AMD/Apple/Pascal forks were screened by branch and commit title only. Private or deleted forks are invisible.

## Which ideas from Strata forks concern Turing and are not in RustingStrata?

### Takeaway
The Turing work sits in Strata's main line (Niko1221/strata), not in the named forks. NentoR and alesha-pro target sm_86. These are C++/CUDA ideas: they need a rewrite, not a patch.

### Cited Findings
- Strata's sm_75 kernel series is on by default since 0.2.23, bitwise equal to the old kernels. No change was measured on an RTX 2080 Ti with one pack; issue #7041 reports +5 to +21% cold prefill from 32K to 207K — [DETAILS.md](https://github.com/Niko1221/strata/blob/main/docs/DETAILS.md)
- `STRATA_MTP_ROOM_MIN`: lends the draft layer's experts (about 675 MiB) to prompt reading. Author: +17 to +23% prompt speed on an RTX 2060 SUPER 8 GB; a P100 limited to 8 GB gained 0.5% or nothing. Off by default — [DETAILS.md](https://github.com/Niko1221/strata/blob/main/docs/DETAILS.md)
- `STRATA_BF16_TC=1`: BF16 projections on FP16 tensor cores. Quadro RTX 8000 48 GB, IQ3_S (another model): 32K prefill 1135 -> 1416; with `SELECT_SIMT` 1501; no decode gain; 3 of 9 replies changed. Needs tensor cores, so not the 1660 — [OLDER_GPUS.md](https://github.com/Niko1221/strata/blob/main/docs/OLDER_GPUS.md)
- Negative: tensor cores for BF16 decode on an RTX 2070 were 0.45-0.77x the normal speed — [benchmark](https://github.com/Niko1221/strata/blob/main/docs/bench-results/2026-09-30-tc-gemv-sm75/README.md)
- `STRATA_ROUTE_PRIOR=1.5` (prefer experts on the card): RTX 3060, story +15%, code +37% decode, but 4.5 instead of 5.6 of 10 agent tasks passed. Approximate — [DETAILS.md](https://github.com/Niko1221/strata/blob/main/docs/DETAILS.md)
- persano: one Turing commit, GDN chunk tiles fitted to Turing's shared memory, no number — [b27a486f0](https://github.com/persano/dangerous-strata/commit/b27a486f0). Also an IQ3_XXS/IQ3_S sign-handling kernel without a number in the commit — [d3f3cf62e](https://github.com/persano/dangerous-strata/commit/d3f3cf62e)
- alesha-pro: one commit fixing multi-arch problems including sm_75 register spills, no speed figure — [49bb9b99b](https://github.com/alesha-pro/strata/commit/49bb9b99b). His repo points to a successor, alesha-pro/Tundra, which was not examined — [repo](https://github.com/alesha-pro/strata)
- NentoR: no commit message mentions Turing; the kernel branches are labelled sm_86 — [repo](https://github.com/NentoR/strata)

### Inferences
- The routing-prior result is a warning for motchii's and eiselems' route bias: faster, but likely worse for agent work.
- The MTP-room idea is related to eiselems' slab lending; for RustingStrata the latter is far cheaper to port.

### Gaps
- Strata forks were searched by commit message and docs, so Turing code without a mention could be missed.
- No check of each Strata sm_75 kernel against RustingStrata's equivalents.
